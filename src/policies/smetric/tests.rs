#![cfg(all(test, feature = "cpu", feature = "ready"))]
//! Comprehensive unit tests for the standalone tree-based SMetric policy.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use http::{HeaderMap, HeaderValue};
use serde_json::{json, Value};

use super::config::{
    SMetricConfig, MAX_EVICTION_INTERVAL_SECS, MAX_TTFT_SLO_SECS, MIN_MAX_TREE_SIZE,
};
use super::observe::{FirstTokenObserver, Observation, MAX_EVENT_BYTES};
use super::prompt::{
    allows_affinity_for_turn, extract_prompt, CacheIdentity, RouteFormat, RoutingPrompt,
    MAX_JSON_DEPTH, MAX_JSON_NODES, SESSION_TURN_HEADER,
};
use super::request::SMetricGuard;
use super::state::{
    prefill_cost, ttft_budget_secs, RateHistory, SMetricState, WorkerState, MAX_COMMIT_CHARS,
    RATE_MIN_SAMPLES, RATE_WINDOW,
};
use super::SMetricPolicy;
use crate::core::{BasicWorker, Worker, WorkerType};
use crate::policies::{
    normalize_model_key, LoadBalancingPolicy, PolicyRequestGuard, PolicyRequestInput,
};

fn test_config(slo: f64, prefill_rate: Option<f64>) -> SMetricConfig {
    SMetricConfig {
        ttft_slo_secs: slo,
        ttft_slo_secs_per_1k_tokens: 0.0,
        attention_crossover_tokens: 0.0,
        prefill_rate,
        max_tree_size: 1000,
        eviction_interval_secs: 0,
    }
}

fn tree_policy(max_tree_size: usize, eviction_interval_secs: u64) -> SMetricPolicy {
    SMetricPolicy::new(SMetricConfig {
        max_tree_size,
        eviction_interval_secs,
        ..test_config(10.0, None)
    })
}

fn worker(url: &str) -> Arc<dyn Worker> {
    Arc::new(BasicWorker::new(url.into(), WorkerType::Regular))
}

fn workers(urls: &[&str]) -> Vec<Arc<dyn Worker>> {
    urls.iter().map(|u| worker(u)).collect()
}

fn prompt(text: &str, est_hit_chars: usize) -> RoutingPrompt {
    RoutingPrompt {
        format: RouteFormat::Chat,
        text: text.to_owned(),
        total_chars: text.chars().count(),
        est_hit_chars,
        cache_identity: CacheIdentity::Shared,
        allow_cache_affinity: true,
        is_prompt_echo: false,
    }
}

fn make_input<'a>(
    route: &'a str,
    body: Option<&'a Value>,
    headers: Option<&'a HeaderMap>,
) -> PolicyRequestInput<'a> {
    PolicyRequestInput {
        route,
        body_json: body,
        headers,
        loads: None,
        colocated: true,
        is_streaming: true,
    }
}

fn extract_route(route: &str, body: &Value) -> Option<RoutingPrompt> {
    extract_prompt(&make_input(route, Some(body), None))
}

fn extract_chat(body: &Value) -> Option<RoutingPrompt> {
    extract_route("/v1/chat/completions", body)
}

fn select_state(
    state: &SMetricState,
    ws: &[Arc<dyn Worker>],
    mut p: RoutingPrompt,
    allow_affinity: bool,
    colocated: bool,
) -> (usize, SMetricGuard) {
    p.allow_cache_affinity = allow_affinity;
    state.select_prefill(ws, &p, None, colocated, true).unwrap()
}

fn pick(state: &SMetricState, ws: &[Arc<dyn Worker>], p: &RoutingPrompt) -> usize {
    state.select_prefill(ws, p, None, true, true).unwrap().0
}

fn pick_mode(
    state: &SMetricState,
    ws: &[Arc<dyn Worker>],
    text: &str,
    hit: usize,
    allow_affinity: bool,
    colocated: bool,
) -> usize {
    select_state(state, ws, prompt(text, hit), allow_affinity, colocated).0
}

fn select_one(state: &SMetricState, w: &Arc<dyn Worker>, text: &str, hit: usize) -> SMetricGuard {
    let p = prompt(text, hit);
    select_state(state, std::slice::from_ref(w), p, false, true).1
}

fn commit_prompt(state: &SMetricState, w: &Arc<dyn Worker>, p: &RoutingPrompt) {
    let ws = std::slice::from_ref(w);
    state
        .select_prefill(ws, p, None, true, true)
        .unwrap()
        .1
        .on_first_output();
}

fn commit_one(state: &SMetricState, w: &Arc<dyn Worker>, text: &str) {
    select_one(state, w, text, 0).on_first_output();
}

fn select_lc(
    policy: &SMetricPolicy,
    ws: &[Arc<dyn Worker>],
    input: &PolicyRequestInput<'_>,
) -> (usize, Option<Arc<dyn PolicyRequestGuard>>) {
    policy
        .select_worker_with_lifecycle(ws, None, None, input)
        .unwrap()
}

fn admit(
    policy: &SMetricPolicy,
    ws: &[Arc<dyn Worker>],
    input: &PolicyRequestInput<'_>,
) -> Arc<dyn PolicyRequestGuard> {
    select_lc(policy, ws, input).1.unwrap()
}

fn worker_state(state: &SMetricState, w: &Arc<dyn Worker>) -> Option<Arc<WorkerState>> {
    let id = SMetricState::instance_id(w);
    state.states.get(&id).map(|s| Arc::clone(&s))
}

fn pending(state: &SMetricState, w: &Arc<dyn Worker>) -> u64 {
    worker_state(state, w).map_or(0, |s| s.pending.load(Ordering::Acquire))
}

fn sample_count(state: &SMetricState, w: &Arc<dyn Worker>) -> usize {
    worker_state(state, w).map_or(0, |s| s.rates.lock().samples.len())
}

fn matched(state: &SMetricState, w: &Arc<dyn Worker>, p: &RoutingPrompt) -> usize {
    state.test_matched_chars(w, p)
}

fn tenant_chars(state: &SMetricState, w: &Arc<dyn Worker>) -> usize {
    let key = normalize_model_key(w.model_id());
    let tenant = SMetricState::tenant_key(w);
    state
        .trees
        .get(key)
        .and_then(|t| t.tenant_char_count.get(tenant.as_str()).map(|c| *c))
        .unwrap_or(0)
}

fn track(state: &SMetricState, w: &Arc<dyn Worker>, work: u64) -> SMetricGuard {
    let _retired = state.retired.read();
    let epoch = state.flush_epoch.load(Ordering::Acquire);
    let ws = state.get_or_create_state(w);
    SMetricGuard::new(ws, epoch, work, false, false, false, None, None)
}

fn has_eviction_thread(state: &SMetricState) -> bool {
    state.eviction.handle.lock().is_some()
}

fn wait_until(timeout: Duration, mut pred: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + timeout;
    while !pred() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    pred()
}

fn assert_all_scoped_distinct(ids: &[CacheIdentity]) {
    for (i, id) in ids.iter().enumerate() {
        assert!(matches!(id, CacheIdentity::Scoped(_)));
        for (j, other) in ids.iter().enumerate().skip(i + 1) {
            assert_ne!(id, other, "collision at ({i}, {j})");
        }
    }
}

// =========================================================================
// 1. Config Validation
// =========================================================================

#[test]
fn config_validation_accepts_valid_and_rejects_invalid_values() {
    fn cfg_ok(mutate: impl FnOnce(&mut SMetricConfig)) -> bool {
        let mut cfg = SMetricConfig::default();
        mutate(&mut cfg);
        cfg.validate().is_ok()
    }

    assert!(SMetricConfig::default().validate().is_ok());
    assert!(cfg_ok(|c| {
        c.ttft_slo_secs = 0.0;
        c.ttft_slo_secs_per_1k_tokens = 0.25;
        c.attention_crossover_tokens = 0.0;
        c.prefill_rate = Some(2500.0);
        c.max_tree_size = 4096;
        c.eviction_interval_secs = 0;
    }));
    assert!(cfg_ok(|c| {
        c.ttft_slo_secs = MAX_TTFT_SLO_SECS;
        c.ttft_slo_secs_per_1k_tokens = MAX_TTFT_SLO_SECS;
    }));
    assert!(cfg_ok(|c| c.max_tree_size = MIN_MAX_TREE_SIZE));
    assert!(!cfg_ok(|c| {
        c.ttft_slo_secs = 0.0;
        c.ttft_slo_secs_per_1k_tokens = 0.0;
    }));

    for secs in [0, 1, MAX_EVICTION_INTERVAL_SECS] {
        assert!(cfg_ok(|c| c.eviction_interval_secs = secs));
    }
    for bad in [MAX_EVICTION_INTERVAL_SECS + 1, u64::MAX] {
        assert!(!cfg_ok(|c| c.eviction_interval_secs = bad));
    }
    for cross in [0.0, 1.0, 16_384.0] {
        assert!(cfg_ok(|c| c.attention_crossover_tokens = cross));
    }
    for bad in [-1.0, 0.5, 0.999, f64::NAN, f64::INFINITY] {
        assert!(!cfg_ok(|c| c.attention_crossover_tokens = bad));
    }
    for bad in [
        -0.1,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        MAX_TTFT_SLO_SECS + 0.001,
        1e308,
    ] {
        assert!(!cfg_ok(|c| c.ttft_slo_secs = bad));
        assert!(!cfg_ok(|c| c.ttft_slo_secs_per_1k_tokens = bad));
    }
    for bad in [0.0, -10.0, f64::NAN, f64::INFINITY] {
        assert!(!cfg_ok(|c| c.prefill_rate = Some(bad)));
    }
    for bad in [0, 77, MIN_MAX_TREE_SIZE - 1] {
        assert!(!cfg_ok(|c| c.max_tree_size = bad));
    }
    assert!(
        serde_json::from_str::<SMetricConfig>(r#"{"ttft_slo_secs": 1.0, "bogus": 2}"#).is_err()
    );
}

// =========================================================================
// 2. Prompt Extraction, Multimodal Gating, Cache Isolation & Turn Header
// =========================================================================

#[test]
fn prompt_extraction_chat_completion_generate_and_unsupported_routes() {
    let p1 = extract_chat(&json!({"model": "qwen3-8b", "messages": [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": [{"type": "text", "text": "Hello"}]}
    ]}))
    .unwrap();
    assert_eq!((p1.format, p1.est_hit_chars), (RouteFormat::Chat, 0));
    assert!(!p1.allow_cache_affinity && !p1.is_prompt_echo);
    assert!(matches!(p1.cache_identity, CacheIdentity::Scoped(_)));

    let p2 = extract_chat(&json!({"model": "qwen3-8b", "messages": [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
        {"role": "assistant", "content": "Hi there!"},
        {"role": "user", "content": "Follow-up"}
    ]}))
    .unwrap();
    assert!(p2.allow_cache_affinity && p2.text.starts_with(&p1.text));
    assert!(p2.est_hit_chars == p1.total_chars && p2.est_hit_chars < p2.total_chars);
    assert_eq!(p1.cache_identity, p2.cache_identity);

    let reordered = extract_chat(&json!({"model": "qwen3-8b", "messages": [
        {"content": "You are helpful.", "role": "system"},
        {"content": [{"text": "Hello", "type": "text"}], "role": "user"}
    ]}))
    .unwrap();
    assert_eq!(p1.text, reordered.text);

    let pc = extract_route("/v1/completions", &json!({"prompt": "Once upon a time"})).unwrap();
    assert!(pc.format == RouteFormat::Completion && pc.text == "Once upon a time");
    assert!(
        pc.est_hit_chars == 16
            && pc.allow_cache_affinity
            && pc.cache_identity == CacheIdentity::Shared
    );

    let gen_b = json!({"text": "Gen prompt", "sampling_params": {"max_new_tokens": 64, "temperature": 0.2}});
    let pg = extract_route("/generate", &gen_b).unwrap();
    assert!(pg.format == RouteFormat::Generate && pg.text == "Gen prompt");
    assert!(pg.allow_cache_affinity && pg.cache_identity == CacheIdentity::Shared);
    let pg2 = extract_route("/generate", &json!({"prompt": "Fallback"})).unwrap();
    assert_eq!(pg2.text, "Fallback");
    let gen_op = json!({"text": "Opaque", "sampling_params": {"cache_salt": "s"}});
    assert_eq!(
        extract_route("/generate", &gen_op).unwrap().cache_identity,
        CacheIdentity::Unknown
    );

    let comp = "/v1/completions";
    let chat = "/v1/chat/completions";
    for (route, body) in [
        ("/v1/embeddings", json!({"input": "embed me"})),
        ("/v1/rerank", json!({"query": "q", "documents": ["d"]})),
        (comp, json!({"prompt": [101, 102, 103]})),
        (comp, json!({"prompt": ["a", "b"]})),
        (comp, json!({"prompt": [[1, 2], [3, 4]]})),
        (comp, json!({"prompt": "def f():", "suffix": "return 0"})),
        ("/generate", json!({"input_ids": [1, 2, 3]})),
        ("/generate", json!({"prompt": ["batch1", "batch2"]})),
        (
            chat,
            json!({"messages": [{"role": "moderator", "content": "x"}]}),
        ),
    ] {
        assert!(extract_route(route, &body).is_none(), "{route} {body}");
    }
    assert!(extract_prompt(&make_input(chat, None, None)).is_none());
    for sfx in [json!(null), json!("")] {
        assert!(extract_route(comp, &json!({"prompt": "f", "suffix": sfx})).is_some());
    }
}

#[test]
fn prompt_extraction_rejects_multimodal_in_user_tool_and_out_of_band_fields() {
    let image = json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}});
    assert!(extract_chat(&json!({"messages": [
        {"role": "assistant", "content": "prior"},
        {"role": "user", "content": [{"type": "text", "text": "describe"}, image.clone()]}
    ]}))
    .is_none());

    for bad_tool in [
        json!([image.clone()]),
        json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}),
        json!({"type": "input_audio", "input_audio": {"data": "AA=="}}),
        json!({"result": {"content": [{"type": "future_media", "payload": "AQID"}]}}),
        json!([[image]]),
    ] {
        let body = json!({"messages": [
            {"role": "assistant", "content": "prior"},
            {"role": "tool", "tool_call_id": "call_1", "content": bad_tool}
        ]});
        assert!(extract_chat(&body).is_none(), "{body}");
    }

    for ok_tool in [
        json!("plain tool result"),
        json!([{"type": "text", "text": "tool result"}]),
        json!({"type": "invoice", "total": 21, "items": [{"type": "product", "name": "image_url"}], "image_url": "https://example.com/p.png"}),
        json!({"result": {"content": [{"type": "text", "text": "nested text"}]}}),
    ] {
        let body = json!({"messages": [
            {"role": "user", "content": "ask"},
            {"role": "assistant", "content": "prior"},
            {"role": "tool", "tool_call_id": "call_1", "content": ok_tool}
        ]});
        assert!(extract_chat(&body).unwrap().allow_cache_affinity);
    }

    for key in [
        "multi_modal_data",
        "mm_processor_kwargs",
        "prompt_embeds",
        "input_embeds",
        "input_embeddings",
        "features",
    ] {
        let chat_b = json!({"messages": [{"role": "user", "content": "<image>"}], key: [1]});
        assert!(extract_chat(&chat_b).is_none());
        assert!(extract_route("/v1/completions", &json!({"prompt": "x", key: [1]})).is_none());
        assert!(extract_route("/generate", &json!({"text": "x", key: [1]})).is_none());
        assert!(extract_route("/v1/completions", &json!({"prompt": "ok", key: null})).is_some());
    }
}

#[test]
fn cache_identity_chat_compat_tools_generate_params_and_cross_format_matrix() {
    let msgs = json!([
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "prior"},
        {"role": "user", "content": "hi"}
    ]);
    let tools = json!([{"type": "function", "function": {"name": "ping"}}]);
    let fns = json!([{"name": "ping", "parameters": {"type": "object"}}]);
    let chat = |mut body: Value| -> RoutingPrompt {
        body.as_object_mut()
            .unwrap()
            .entry("messages")
            .or_insert_with(|| msgs.clone());
        extract_chat(&body).expect("chat prompt")
    };
    let cid = |body: Value| chat(body).cache_identity;
    let comp_p = |b: Value| extract_route("/v1/completions", &b).unwrap();
    let gen_p = |b: Value| extract_route("/generate", &b).unwrap();
    let gen_id = |b: Value| gen_p(b).cache_identity;

    // 1. Shared defaults, bool normalization (chat + completions), and null opaque keys.
    for shared in [
        json!({}),
        json!({"skip_reading_prefix_cache": false, "prompt_logprobs": false, "extra_body": null}),
        json!({"logprobs": true, "top_logprobs": 2}),
        json!({"chat_template_content_format": null}),
        json!({"continue_final_message": false, "add_generation_prompt": true, "add_special_tokens": true}),
    ] {
        let p = chat(shared);
        assert!(
            p.cache_identity == CacheIdentity::Shared
                && p.allow_cache_affinity
                && !p.is_prompt_echo
        );
    }
    let m_base = cid(json!({"model": "qwen3-8b"}));
    let m_def = cid(
        json!({"model": "qwen3-8b", "continue_final_message": false, "add_generation_prompt": true, "add_special_tokens": true}),
    );
    assert_eq!(m_base, m_def);
    assert_all_scoped_distinct(&[
        cid(json!({"continue_final_message": true})),
        cid(json!({"add_generation_prompt": false})),
        cid(json!({"add_special_tokens": false})),
    ]);
    assert_eq!(
        comp_p(json!({"prompt": "hi"})).cache_identity,
        CacheIdentity::Shared
    );
    assert_eq!(
        comp_p(json!({"prompt": "hi", "add_special_tokens": true})).cache_identity,
        CacheIdentity::Shared
    );
    assert!(matches!(
        comp_p(json!({"prompt": "hi", "add_special_tokens": false})).cache_identity,
        CacheIdentity::Scoped(_)
    ));

    // 2. Model/adapter/salt isolation, delimiter injection resistance, canonical kwargs.
    assert_ne!(
        cid(json!({"model": "base"})),
        cid(json!({"model": "sql-lora"}))
    );
    assert_ne!(
        cid(json!({"lora_name": "a\0salt=b", "cache_salt": "c"})),
        cid(json!({"lora_name": "a", "cache_salt": "b\0salt=c"}))
    );
    assert_eq!(
        cid(json!({"chat_template_kwargs": {"a": 1, "b": {"x": 1, "y": 2}}})),
        cid(json!({"chat_template_kwargs": {"b": {"y": 2, "x": 1}, "a": 1}}))
    );

    // 3. Empty `tools: []` / `functions: []` match omitted (prompt text and cache identity).
    let base_text = chat(json!({})).text;
    for empty_defs in [
        json!({"tools": []}),
        json!({"tools": [], "tool_choice": "none"}),
        json!({"tools": [], "tool_choice": {"type": "function", "function": {"name": "ping"}}}),
        json!({"functions": []}),
        json!({"functions": [], "function_call": "none"}),
        json!({"functions": [], "function_call": {"name": "ping"}}),
    ] {
        let p = chat(empty_defs);
        assert_eq!(p.text, base_text);
        assert_eq!(p.cache_identity, CacheIdentity::Shared);
    }

    // 4. Non-empty `tools`/`functions` with default vs non-default string & object choices.
    for shared_choice in [
        json!({"tools": tools}),
        json!({"tools": tools, "tool_choice": null}),
        json!({"tools": tools, "tool_choice": "auto"}),
        json!({"tool_choice": "none"}),
        json!({"functions": fns}),
        json!({"functions": fns, "function_call": "auto"}),
        json!({"function_call": "none"}),
    ] {
        assert_eq!(cid(shared_choice), CacheIdentity::Shared);
    }
    let tc_a = json!({"type": "function", "function": {"name": "ping"}});
    let tc_b = json!({"function": {"name": "ping"}, "type": "function"});
    let tc_allow = json!({"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": [{"type": "function", "function": {"name": "ping"}}]}});
    assert_eq!(
        cid(json!({"tools": tools, "tool_choice": tc_a})),
        cid(json!({"tools": tools, "tool_choice": tc_b}))
    );
    assert_all_scoped_distinct(&[
        cid(json!({"tools": tools, "tool_choice": "none"})),
        cid(json!({"tools": tools, "tool_choice": "required"})),
        cid(json!({"tools": tools, "tool_choice": tc_a})),
        cid(json!({"tools": tools, "tool_choice": tc_allow})),
        cid(json!({"functions": fns, "function_call": "none"})),
        cid(json!({"functions": fns, "function_call": {"name": "ping"}})),
    ]);
    assert_ne!(
        cid(json!({"model": "qwen3-8b", "tools": tools, "tool_choice": "auto"})),
        cid(json!({"model": "qwen3-8b", "tools": tools, "tool_choice": "none"}))
    );

    // 5. Opaque keys and invalid types -> Unknown.
    for opaque in [
        json!({"lora_path": "a", "lora_name": "b"}),
        json!({"lora_path": ["a", "b"]}),
        json!({"cache_salt": 123}),
        json!({"lora_request": {"lora_name": "a"}}),
        json!({"chat_template": "{{ messages }}"}),
        json!({"chat_template_content_format": "openai"}),
        json!({"truncate_prompt_tokens": 128}),
        json!({"extra_body": {"cache_salt": "t1"}}),
        json!({"sampling_params": {"top_k": 4}}),
        json!({"add_generation_prompt": "yes"}),
        json!({"continue_final_message": 1}),
    ] {
        assert_eq!(cid(opaque), CacheIdentity::Unknown);
    }

    // 6. Prefix-cache read gates and echo detection (including nested containers).
    for disabled in [
        json!({"skip_reading_prefix_cache": true}),
        json!({"extra_body": {"skip_reading_prefix_cache": true}}),
        json!({"prompt_logprobs": 1}),
        json!({"prompt_logprobs": 0}),
        json!({"echo": true, "logprobs": true}),
        json!({"echo": true, "extra_body": {"logprobs": 1}}),
    ] {
        let p = chat(disabled);
        assert_eq!(p.cache_identity, CacheIdentity::Unknown);
        assert!(!p.allow_cache_affinity);
    }
    let pe = comp_p(json!({"prompt": "echo", "echo": true}));
    assert!(
        pe.cache_identity == CacheIdentity::Shared && pe.allow_cache_affinity && pe.is_prompt_echo
    );
    for c in ["extra_body", "sampling_params", "sampling_parameters"] {
        assert!(comp_p(json!({"prompt": "nested echo", c: {"echo": true}})).is_prompt_echo);
    }

    // 7. Chat compat: `developer`, assistant `refusal`, `audio`, and `modalities`.
    let compat_ok = json!({
        "audio": null,
        "modalities": ["text"],
        "messages": [
            {"role": "developer", "content": "Follow safety policy."},
            {"role": "user", "content": "Do something unsafe."},
            {"role": "assistant", "audio": null, "content": [
                {"type": "text", "text": "Sorry: "},
                {"type": "refusal", "refusal": "I cannot assist with that."}
            ]},
            {"role": "user", "content": "Okay, thanks."}
        ]
    });
    assert!(extract_chat(&compat_ok).unwrap().allow_cache_affinity);
    for rejected in [
        json!({"messages": [{"role": "user", "content": [{"type": "refusal", "refusal": "no"}]}]}),
        json!({"messages": [{"role": "assistant", "content": [{"type": "refusal", "refusal": 42}]}]}),
        json!({"messages": [{"role": "assistant", "content": "hi", "audio": {"id": "a1"}}, {"role": "user", "content": "next"}]}),
        json!({"audio": {"voice": "alloy", "format": "wav"}, "messages": [{"role": "user", "content": "speak"}]}),
        json!({"modalities": ["text", "audio"], "messages": [{"role": "user", "content": "speak"}]}),
        json!({"modalities": ["audio"], "messages": [{"role": "user", "content": "speak"}]}),
        json!({"modalities": "audio", "messages": [{"role": "user", "content": "speak"}]}),
    ] {
        assert!(extract_chat(&rejected).is_none(), "{rejected}");
    }

    // 8. `/generate` `parameters.{return_full_text, decoder_input_details, truncate}`.
    let g_echo = gen_p(json!({"text": "hi", "parameters": {"return_full_text": true}}));
    assert!(g_echo.is_prompt_echo && g_echo.allow_cache_affinity);
    assert_eq!(g_echo.cache_identity, CacheIdentity::Shared);
    let g_dec = gen_p(json!({"text": "hi", "parameters": {"decoder_input_details": true}}));
    assert!(!g_dec.allow_cache_affinity && g_dec.cache_identity == CacheIdentity::Unknown);
    assert_eq!(gen_id(json!({"text": "hi"})), CacheIdentity::Shared);
    assert_eq!(
        gen_id(json!({"text": "hi", "parameters": {"truncate": null}})),
        CacheIdentity::Shared
    );
    let g512 = gen_id(json!({"text": "hi", "parameters": {"truncate": 512}}));
    let g1024 = gen_id(json!({"text": "hi", "parameters": {"truncate": 1024}}));
    assert!(matches!(g512, CacheIdentity::Scoped(_)) && g512 != g1024);
    assert_eq!(
        gen_id(json!({"text": "hi", "parameters": "bad"})),
        CacheIdentity::Unknown
    );

    // 9. Cross-format isolation: Chat, Completion, Generate never alias on identical bytes/scope.
    let policy = SMetricPolicy::new(test_config(10.0, Some(1000.0)));
    let ws = workers(&["http://w0", "http://w1"]);
    let bytes = "{\"content\":\"hello world\",\"role\":\"assistant\"}\n";
    let mk = |format, cache_identity| RoutingPrompt {
        format,
        cache_identity,
        ..prompt(bytes, bytes.chars().count())
    };
    for id in [CacheIdentity::Shared, CacheIdentity::Scoped("c".repeat(64))] {
        let p_chat = mk(RouteFormat::Chat, id.clone());
        commit_prompt(&policy.state, &ws[1], &p_chat);
        ws[1].increment_load();
        assert_eq!(pick(&policy.state, &ws, &p_chat), 1);
        let p_comp = mk(RouteFormat::Completion, id.clone());
        assert_eq!(pick(&policy.state, &ws, &p_comp), 0);
        assert_eq!(pick(&policy.state, &ws, &mk(RouteFormat::Generate, id)), 0);
        ws[1].decrement_load();
    }
}

#[test]
fn depth_node_cap_and_bounded_utf8_writer_fail_closed() {
    let nested = |key: &str, depth: usize| {
        (0..depth).fold(json!("leaf"), |v, _| {
            let mut m = serde_json::Map::new();
            m.insert(key.to_owned(), v);
            Value::Object(m)
        })
    };
    let over = MAX_JSON_DEPTH + 4;
    let mut big_obj = serde_json::Map::new();
    for i in 0..(MAX_JSON_NODES + 16) {
        big_obj.insert(format!("k{i}"), json!(1));
    }
    let user = json!([{"role": "user", "content": "hi"}]);
    for bad_chat in [
        json!({"messages": [{"role": "tool", "tool_call_id": "t1", "content": nested("n", over)}]}),
        json!({"tools": [nested("s", over)], "messages": user}),
        json!({"tools": [Value::Object(big_obj.clone())], "messages": user}),
        json!({"messages": [{"role": "tool", "tool_call_id": "t1", "content": Value::Object(big_obj.clone())}]}),
    ] {
        assert!(extract_chat(&bad_chat).is_none());
    }
    let deep_extra = json!({"prompt": "hello", "extra_body": nested("extra_body", over)});
    assert!(extract_route("/v1/completions", &deep_extra).is_none());

    for unknown_body in [
        json!({"chat_template_kwargs": nested("k", over), "messages": user}),
        json!({"tools": [{"type": "function", "function": {"name": "ping"}}], "tool_choice": nested("c", over), "messages": user}),
        json!({"chat_template_kwargs": Value::Object(big_obj), "messages": user}),
    ] {
        assert_eq!(
            extract_chat(&unknown_body).unwrap().cache_identity,
            CacheIdentity::Unknown
        );
    }

    let utf8_long = "中".repeat(MAX_COMMIT_CHARS + 123);
    let pc = extract_chat(&json!({"messages": [{"role": "user", "content": utf8_long}]})).unwrap();
    assert_eq!(pc.text.chars().count(), MAX_COMMIT_CHARS);
    assert!(pc.total_chars > MAX_COMMIT_CHARS + 123);
    for (route, field) in [("/v1/completions", "prompt"), ("/generate", "text")] {
        let p = extract_route(route, &json!({field: utf8_long})).unwrap();
        assert_eq!(p.text.chars().count(), MAX_COMMIT_CHARS);
        assert_eq!(
            (p.total_chars, p.est_hit_chars),
            (MAX_COMMIT_CHARS + 123, MAX_COMMIT_CHARS + 123)
        );
    }
}

#[test]
fn session_turn_header_gates_first_turn_affinity() {
    assert!(allows_affinity_for_turn(None));
    assert!(allows_affinity_for_turn(Some(&HeaderMap::new())));

    let check = |vals: &[&str], expected: bool| {
        let mut h = HeaderMap::new();
        for v in vals {
            h.append(SESSION_TURN_HEADER, HeaderValue::from_str(v).unwrap());
        }
        assert_eq!(allows_affinity_for_turn(Some(&h)), expected, "{vals:?}");
    };
    for v in ["0", "1", "01", "+1", " 0", "1 ", " 01 "] {
        check(&[v], false);
    }
    for v in ["2", "4294967295", "", "invalid", "-1", "4294967296", " 2 "] {
        check(&[v], true);
    }
    check(&["1", "2"], false);
    check(&["2", "1"], false);
    check(&["2", " 1 "], false);
    check(&["2", "3"], true);

    let mut binary = HeaderMap::new();
    let bad_utf8 = HeaderValue::from_bytes(b"\xff").unwrap();
    binary.insert(SESSION_TURN_HEADER, bad_utf8);
    assert!(allows_affinity_for_turn(Some(&binary)));

    let body = json!({"messages": [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "prior"},
        {"role": "user", "content": "next"}
    ]});
    for (turn, expected) in [("1", false), ("2", true)] {
        let mut h = HeaderMap::new();
        h.insert(SESSION_TURN_HEADER, HeaderValue::from_static(turn));
        let p = extract_prompt(&make_input("/v1/chat/completions", Some(&body), Some(&h))).unwrap();
        assert_eq!(p.allow_cache_affinity, expected);
    }
}

// =========================================================================
// 3. SSE FirstTokenObserver
// =========================================================================

#[test]
fn sse_observer_outputs_splits_bom_errors_echo_and_oversized_events() {
    for frame in [
        "data: {\"choices\":[{\"text\":\"hello\"}]}\n\n",
        "data: {\"choices\":[{\"token_ids\":[17],\"text\":\"\"}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"thinking\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"reasoning\":\"thinking\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"refusal\":\"cannot comply\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"function\":{\"arguments\":\"{\"}}]}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"function_call\":{\"name\":\"lookup\"}}}]}\n\n",
        "data: {\"text\":\"native generate token\"}\n\n",
        "data: {\"error\":null,\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n",
        "\u{feff}data: {\"choices\":[{\"delta\":{\"content\":\"bom\"}}]}\r\r",
    ] {
        let mut obs = FirstTokenObserver::default();
        assert_eq!(obs.observe(frame.as_bytes()), Observation::Output, "{frame:?}");
        assert!(obs.stopped && obs.event.capacity() == 0);
        assert_eq!(obs.observe(b"data: [DONE]\n\n"), Observation::None);
    }

    let mut obs = FirstTokenObserver::default();
    let part1 = b"event: message\nid: 1\n: keepalive\ndata: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\ndata: {\"choices\":\r\n";
    let part2 =
        b"data: [{\"index\":0,\"delta\":{}},{\"index\":1,\"delta\":{\"content\":\"hi\"}}]}\r\n\r\n";
    assert_eq!(obs.observe(part1), Observation::None);
    assert_eq!(obs.observe(part2), Observation::Output);

    let event = "\u{feff}data: {\"choices\":[{\"text\":\"ok\"}]}\r\n\r\n";
    let mut byte_obs = FirstTokenObserver::default();
    for (i, &b) in event.as_bytes().iter().enumerate() {
        let exp = (i + 1 == event.len() - 1).then_some(Observation::Output);
        assert_eq!(byte_obs.observe(&[b]), exp.unwrap_or(Observation::None));
    }
    let dup = b"\xef\xbb\xbf\xef\xbb\xbfdata: {\"choices\":[{\"text\":\"no\"}]}\n\n";
    assert_eq!(
        FirstTokenObserver::default().observe(dup),
        Observation::None
    );

    for err in [
        "data: {\"error\":\"failed\"}\n\n",
        "data: {\"error\":{},\"choices\":[{\"text\":\"not output\"}]}\n\n",
        "data: {\"object\":\"error\",\"choices\":[{\"text\":\"not output\"}]}\n\n",
        "event: error\ndata: {\"choices\":[{\"text\":\"not output\"}]}\n\n",
        "event: error\n\n",
    ] {
        for ignore_echo in [false, true] {
            let mut obs = FirstTokenObserver::new(ignore_echo);
            assert_eq!(obs.observe(err.as_bytes()), Observation::Error);
            assert!(obs.stopped && obs.event.capacity() == 0);
            assert_eq!(obs.observe(b"data: [DONE]\n\n"), Observation::None);
        }
    }

    let mut echo_obs = FirstTokenObserver::new(true);
    let echo_chunk = b"data: {\"choices\":[{\"text\":\"echoed\"}]}\n\n";
    assert_eq!(echo_obs.observe(echo_chunk), Observation::None);
    assert!(!echo_obs.stopped);
    assert_eq!(echo_obs.observe(b"data: [DONE]\n\n"), Observation::Done);
    assert!(echo_obs.stopped && echo_obs.event.capacity() == 0);

    let mut normal_done = FirstTokenObserver::new(false);
    assert_eq!(normal_done.observe(b"data: [DONE]\n\n"), Observation::Done);
    assert!(normal_done.stopped && normal_done.event.capacity() == 0);

    let mut unterminated = FirstTokenObserver::new(false);
    assert_eq!(unterminated.observe(b"data: [DONE]"), Observation::None);
    assert!(!unterminated.stopped);

    let mut big_obs = FirstTokenObserver::new(false);
    assert_eq!(
        big_obs.observe(&vec![b'x'; MAX_EVENT_BYTES]),
        Observation::None
    );
    assert_eq!(big_obs.event.len(), MAX_EVENT_BYTES);
    let tail = b"x\n\ndata: {\"choices\":[{\"text\":\"after\"}]}\n\n";
    assert_eq!(big_obs.observe(tail), Observation::Error);
    assert!(big_obs.stopped && big_obs.event.is_empty() && big_obs.event.capacity() == 0);
    assert_eq!(big_obs.observe(echo_chunk), Observation::None);
}

// =========================================================================
// 4. Cost Model, Scoring, Affinity & Learned Throughput
// =========================================================================

#[test]
fn cost_model_quad_crossover_slo_scaling_and_p90_rate_history() {
    let quad_cfg = SMetricConfig {
        ttft_slo_secs: 1.0,
        ttft_slo_secs_per_1k_tokens: 0.5,
        attention_crossover_tokens: 16_384.0,
        ..test_config(1.0, Some(1000.0))
    };
    assert_eq!(prefill_cost(0.0, 16_384.0, 0.0), 16_384.0);
    assert_eq!(prefill_cost(16_384.0, 16_384.0, 0.0), 24_576.0);
    assert_eq!(prefill_cost(16_384.0, 16_384.0, 8_192.0), 14_336.0);
    assert!((ttft_budget_secs(&quad_cfg, 4_000.0) - 3.0).abs() < 1e-9);

    let mut history = RateHistory::default();
    for r in [0.0, -5.0, f64::NAN, f64::INFINITY] {
        history.record(r);
    }
    assert!(history.samples.is_empty());
    for k in 1..=RATE_MIN_SAMPLES {
        history.record(k as f64 * 100.0);
        assert_eq!(history.rate.is_some(), k == RATE_MIN_SAMPLES);
    }
    assert_eq!(history.rate, Some(700.0));
    for _ in 0..RATE_WINDOW {
        history.record(2000.0);
    }
    assert_eq!(history.samples.len(), RATE_WINDOW);
    assert_eq!(history.rate, Some(2000.0));
}

#[test]
fn affinity_ttft_spill_all_overflow_stickiness_and_equal_hit_tie_break() {
    let policy = SMetricPolicy::new(test_config(20.0, Some(1.0)));
    let s = &policy.state;
    let ws = workers(&["http://one", "http://two", "http://three"]);

    let (idx0, g0) = select_state(s, &ws[..2], prompt("shared", 0), false, false);
    assert_eq!(idx0, 0);
    g0.on_first_output();

    // Overload w0 past TTFT budget -> continuation spills to w1.
    let busy0 = track(s, &ws[0], 100);
    let (idx1, g1) = select_state(s, &ws[..2], prompt("shared plus", 6), true, false);
    assert_eq!(idx1, 1);
    g1.on_first_output();

    // All-overflow -> stick to w1 (longer cached history); adding feasible w2 spills to w2.
    let busy1 = track(s, &ws[1], 1000);
    assert_eq!(
        pick_mode(s, &ws[..2], "shared plus more", 11, true, false),
        1
    );
    (0..2).for_each(|_| ws[2].increment_load());
    assert_eq!(pick_mode(s, &ws, "shared plus more", 11, true, true), 2);
    (0..2).for_each(|_| ws[2].decrement_load());
    drop((busy0, busy1));

    // Equal-hit tie-break among warm workers: lower queued wins regardless of round-robin start.
    select_one(s, &ws[1], "shared", 6).on_first_output();
    let busy0_small = track(s, &ws[0], 10);
    for _ in 0..3 {
        assert_eq!(pick_mode(s, &ws[..2], "shared", 6, true, false), 1);
    }
    drop(busy0_small);
    assert_eq!((pending(s, &ws[0]), pending(s, &ws[1])), (0, 0));
}

#[test]
fn hit_ratio_cold_balancing_colocated_burst_and_loads_override() {
    let config = test_config(10.0, Some(1.0));
    let ws = workers(&["http://one", "http://two"]);

    // 1. Cold completion (`hit == 0`) balances to w0; 10/20 = 0.50 balances; 10/19 > 0.50 sticks.
    let policy = SMetricPolicy::new(config.clone());
    ws[1].increment_load();
    let comp = |t: &str| RoutingPrompt {
        format: RouteFormat::Completion,
        ..prompt(t, t.len())
    };
    assert_eq!(pick(&policy.state, &ws, &comp("cold completion")), 0);
    commit_prompt(&policy.state, &ws[1], &comp("0123456789"));
    assert_eq!(pick(&policy.state, &ws, &comp("0123456789abcdefghij")), 0);
    assert_eq!(pick(&policy.state, &ws, &comp("0123456789abcdefghi")), 1);
    ws[1].decrement_load();

    // 2. Colocated burst with `prev_pending > 0` and stale `inflight == 0` gets effective_inflight >= 1.
    let burst = SMetricState::new(test_config(1000.0, Some(1000.0)));
    let w0_pending = track(&burst, &ws[0], 500);
    for _ in 0..3 {
        assert_eq!(pick_mode(&burst, &ws, "cold burst", 0, false, true), 1);
    }
    ws[1].increment_load();
    assert_eq!(pick_mode(&burst, &ws, "cold burst", 0, false, true), 1);
    ws[1].decrement_load();
    drop(w0_pending);

    // 3. Colocated counts inflight (even when cost == 0 via `queued.max(1)`); P/D ignores inflight.
    (0..3).for_each(|_| ws[0].increment_load());
    ws[1].increment_load();
    let (col, pd) = (
        SMetricState::new(config.clone()),
        SMetricState::new(config.clone()),
    );
    assert_eq!(pick_mode(&col, &ws, "first turn", 0, false, true), 1);
    assert_eq!(pick_mode(&pd, &ws, "first turn", 0, false, false), 0);
    let zero_cost = SMetricState::new(config.clone());
    commit_one(&zero_cost, &ws[0], "first turn");
    (0..5).for_each(|_| ws[0].increment_load());
    assert_eq!(pick_mode(&zero_cost, &ws, "first turn", 0, false, true), 1);

    // 4. `input.loads` overrides `worker.load()` in both SMetric selection and fallback balancing.
    let loads_p = SMetricPolicy::new(config);
    let loads = [0usize, 10usize];
    let chat_b = json!({"messages": [{"role": "user", "content": "hello world"}]});
    let chat_in = PolicyRequestInput {
        loads: Some(&loads),
        ..make_input("/v1/chat/completions", Some(&chat_b), None)
    };
    let (picked, guard) = select_lc(&loads_p, &ws, &chat_in);
    assert!(picked == 0 && guard.is_some());

    let embed_b = json!({"input": "embed"});
    let fb_in = PolicyRequestInput {
        loads: Some(&loads),
        is_streaming: false,
        ..make_input("/v1/embeddings", Some(&embed_b), None)
    };
    let (fb_idx, fb_g) = select_lc(&loads_p, &ws, &fb_in);
    assert!(fb_idx == 0 && fb_g.is_none());
}

#[test]
fn learned_rate_triggers_migration_fixed_rate_disables_learning_and_skips_streaming_est() {
    let config = test_config(20.0, None);
    let ws = workers(&["http://one", "http://two"]);
    let dynamic = SMetricState::new(config.clone());

    let mut seed = prompt("shared", 0);
    seed.allow_cache_affinity = false;
    dynamic
        .select_prefill(&ws, &seed, None, false, false)
        .unwrap()
        .1
        .on_complete(true);
    let queued = track(&dynamic, &ws[0], 100);
    assert_eq!(pick_mode(&dynamic, &ws, "shared plus", 6, true, false), 0);

    for i in 0..RATE_MIN_SAMPLES {
        let other = track(&dynamic, &ws[0], 13);
        let guard = select_one(&dynamic, &ws[0], &format!("prefill-{i}"), 0);
        assert!(guard.inner.work > 0 && guard.inner.sample_rate);
        assert!(pending(&dynamic, &ws[0]) > 113);
        guard.backdate_for_test(Duration::from_secs(3));
        guard.on_first_output();
        guard.on_first_output(); // Idempotent.
        assert_eq!(pending(&dynamic, &ws[0]), 113);
        drop(other);
        let st = worker_state(&dynamic, &ws[0]).unwrap();
        assert_eq!(st.rates.lock().samples.len(), i + 1);
        assert_eq!(st.rates.lock().rate.is_some(), i + 1 == RATE_MIN_SAMPLES);
    }
    assert_eq!(pick_mode(&dynamic, &ws, "shared plus", 6, true, false), 1);
    drop(queued);

    // Fixed `prefill_rate`: disables learning, skips `est_prefill` on streaming, sets on non-streaming.
    let fixed = SMetricState::new(SMetricConfig {
        prefill_rate: Some(1000.0),
        ..config
    });
    let g_stream = select_one(&fixed, &ws[0], "fixed prefill", 0);
    assert_eq!(g_stream.inner.estimated_prefill, None);
    g_stream.backdate_for_test(Duration::from_millis(1));
    g_stream.on_first_output();
    assert_eq!(sample_count(&fixed, &ws[0]), 0);

    let w0 = std::slice::from_ref(&ws[0]);
    let p_ns = prompt("fixed non-stream", 0);
    let (_, g_ns) = fixed.select_prefill(w0, &p_ns, None, true, false).unwrap();
    assert!(g_ns.inner.estimated_prefill.is_some());
}

// =========================================================================
// 5. Lifecycle, Streaming Commit Guard, Non-Streaming Timer, Races & Eviction
// =========================================================================

#[test]
fn deferred_tree_commit_streaming_guard_and_echo_lifecycle() {
    let policy = SMetricPolicy::new(test_config(10.0, None));
    assert_eq!(policy.name(), "smetric");
    assert!(policy.tracks_request_load() && policy.uses_request_lifecycle());

    let w = worker("http://lifecycle");
    let ws = std::slice::from_ref(&w);
    let s = &policy.state;
    let body = json!({"prompt": "deferred prefix text"});
    let input = make_input("/v1/completions", Some(&body), None);
    let expected = extract_prompt(&input).unwrap();

    // 1. Unexpected drop, complete(false), and non-committing streaming frames never commit.
    let g = admit(&policy, ws, &input);
    assert!(pending(s, &w) > 0);
    drop(g);
    assert_eq!(pending(s, &w), 0);
    assert_eq!(s.trees.len(), 0);

    admit(&policy, ws, &input).on_complete(false);
    assert_eq!(pending(s, &w), 0);
    assert_eq!(s.trees.len(), 0);

    for chunks in [
        &b""[..],
        b": keepalive\n\n",
        b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
        b"data: {\"error\":\"upstream failed\"}\n\n",
        b"data: {\"error\":\"boom\"}",
        b"data: [DONE]",
    ] {
        let g = admit(&policy, ws, &input);
        if !chunks.is_empty() {
            g.on_stream_chunk(chunks);
        }
        g.on_complete(true);
        assert_eq!(pending(s, &w), 0);
        assert_eq!(matched(s, &w, &expected), 0, "{chunks:?}");
    }

    // 2. Role-only delta + terminated `[DONE]\n\n` commits without sampling TTFT.
    let g = admit(&policy, ws, &input);
    g.on_stream_chunk(b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n");
    g.on_stream_chunk(b"data: [DONE]\n\n");
    g.on_complete(true);
    assert_eq!(pending(s, &w), 0);
    assert_eq!(matched(s, &w, &expected), expected.total_chars);
    assert_eq!(sample_count(s, &w), 0);

    // 3. Normal SSE output chunk releases pending and commits tree.
    let out_p = SMetricPolicy::new(test_config(10.0, None));
    let g = admit(&out_p, ws, &input);
    g.on_stream_chunk(b"data: {\"choices\":[{\"text\":\"tok\"}]}\n\n");
    assert_eq!(pending(&out_p.state, &w), 0);
    assert_eq!(matched(&out_p.state, &w, &expected), expected.total_chars);
    g.on_complete(true);

    // 4. `echo: true` streaming & non-streaming lifecycle.
    let echo_p = SMetricPolicy::new(test_config(10.0, None));
    let es = &echo_p.state;
    let echo_body = json!({"prompt": "echo prompt body", "echo": true});
    let echo_in = make_input("/v1/completions", Some(&echo_body), None);
    let ep = extract_prompt(&echo_in).unwrap();
    let echo_chunk = b"data: {\"choices\":[{\"text\":\"echo prompt body\"}]}\n\n";
    for tail in [Some(b"data: {\"error\":\"abort\"}\n\n".as_slice()), None] {
        let g = admit(&echo_p, ws, &echo_in);
        g.on_stream_chunk(echo_chunk);
        assert!(pending(es, &w) > 0);
        if let Some(chunk) = tail {
            g.on_stream_chunk(chunk);
        }
        g.on_complete(true);
        assert_eq!((pending(es, &w), matched(es, &w, &ep)), (0, 0));
    }
    let g = admit(&echo_p, ws, &echo_in);
    g.on_stream_chunk(echo_chunk);
    g.on_stream_chunk(b"data: [DONE]\n\n");
    assert_eq!((pending(es, &w), sample_count(es, &w)), (0, 0));
    assert_eq!(matched(es, &w, &ep), ep.total_chars);

    let echo_ns = SMetricPolicy::new(test_config(10.0, None));
    let ns_in = PolicyRequestInput {
        is_streaming: false,
        ..echo_in
    };
    admit(&echo_ns, ws, &ns_in).on_complete(true);
    assert_eq!(matched(&echo_ns.state, &w, &ep), ep.total_chars);
    assert_eq!(sample_count(&echo_ns.state, &w), 0);

    // 5. Legacy `select_worker_with_headers` balances without creating state/trees; `reset` clears all.
    let basic = SMetricPolicy::new(test_config(10.0, None));
    let bs = &basic.state;
    assert_eq!(
        basic.select_worker_with_headers(ws, Some("raw"), None),
        Some(0)
    );
    assert_eq!(basic.select_worker_with_headers(ws, None, None), Some(0));
    assert_eq!(
        (pending(bs, &w), bs.states.len(), bs.trees.len()),
        (0, 0, 0)
    );
    basic.reset();
    assert_eq!((bs.states.len(), bs.trees.len()), (0, 0));
}

#[tokio::test]
async fn non_streaming_timer_releases_pending_cancels_on_drop_and_does_not_retain_weak() {
    for expect_commit in [true, false] {
        // 64 chars = 16 tokens; rate = 1024 tok/s -> 15_625 us exact in IEEE 754.
        let policy = SMetricPolicy::new(test_config(10.0, Some(1024.0)));
        let s = &policy.state;
        let w = worker("http://non-streaming-fast-timer");
        w.increment_load();
        let p = prompt(&"a".repeat(64), 0);
        let ws = std::slice::from_ref(&w);
        let (_, guard) = s.select_prefill(ws, &p, None, true, false).unwrap();
        assert_eq!(
            guard.inner.estimated_prefill,
            Some(Duration::from_micros(15_625))
        );
        assert_eq!(pending(s, &w), 16);

        guard.on_non_streaming_dispatch();
        assert_eq!(Arc::strong_count(&guard.inner), 1);
        tokio::time::timeout(Duration::from_secs(2), async {
            while pending(s, &w) != 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("timer should release pending prefill work");

        assert!(w.load() == 1 && sample_count(s, &w) == 0 && matched(s, &w, &p) == 0);
        guard.on_complete(expect_commit);
        assert_eq!(pending(s, &w), 0);
        assert_eq!(matched(s, &w, &p), if expect_commit { 64 } else { 0 });
        w.decrement_load();
    }

    let policy = SMetricPolicy::new(test_config(20.0, Some(1.0)));
    let w = worker("http://non-streaming-cancelled");
    let weak_worker = Arc::downgrade(&w);
    let ws = std::slice::from_ref(&w);
    let p = prompt(&"b".repeat(80), 0);
    let (_, guard) = policy
        .state
        .select_prefill(ws, &p, None, true, false)
        .unwrap();
    guard.on_non_streaming_dispatch();
    let abort = guard.inner.timer.lock().clone().expect("timer spawned");
    assert!(!abort.is_finished() && Arc::strong_count(&guard.inner) == 1);

    policy.on_worker_removed(&w);
    drop((w, guard));
    tokio::time::timeout(Duration::from_secs(1), async {
        while !abort.is_finished() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("timer must be cancelled promptly on guard drop");
    assert!(weak_worker.strong_count() == 0 && policy.state.trees.is_empty());
}

#[test]
fn fallback_category_mask_balances_and_skips_unhealthy() {
    let ws = workers(&["http://w0", "http://w1"]);
    ws[0].increment_load();
    let policy = SMetricPolicy::new(test_config(10.0, None));
    let s = &policy.state;
    assert_eq!(s.fallback_warnings.load(Ordering::Relaxed), 0);

    for (route, expected_mask) in [
        ("/v1/chat/completions", 1),
        ("/v1/chat/completions?debug=1", 1),
        ("/v1/completions", 3),
        ("/generate", 7),
        ("/v1/embeddings?api_key=secret", 15),
        ("/custom/one", 15),
    ] {
        let (idx, guard) = select_lc(&policy, &ws, &make_input(route, None, None));
        assert!(idx == 1 && guard.is_none());
        assert_eq!(s.fallback_warnings.load(Ordering::Relaxed), expected_mask);
    }
    assert_eq!(ws[1].processed_requests(), 6);

    ws[0].decrement_load();
    assert_eq!(s.balance_least_inflight(&ws, "<generic>", None), Some(0));
    assert_eq!(s.balance_least_inflight(&ws, "<generic>", None), Some(1));
    ws[1].set_healthy(false);
    assert_eq!(
        s.balance_least_inflight(&ws, "/v1/embeddings", None),
        Some(0)
    );
    ws[0].set_healthy(false);
    assert_eq!(s.balance_least_inflight(&ws, "/v1/embeddings", None), None);
}

#[test]
fn worker_removal_preserves_same_url_replacement_prunes_markers_and_survives_race() {
    let policy = SMetricPolicy::new(test_config(10.0, None));
    let s = &policy.state;

    let stale = worker("http://stale-first");
    policy.on_worker_removed(&stale);
    let sw = std::slice::from_ref(&stale);
    assert!(s
        .select_prefill(sw, &prompt("stale", 0), None, true, true)
        .is_none());
    assert_eq!((s.states.len(), s.trees.len()), (0, 0));
    drop(stale);

    let (old, rep) = (worker("http://same-url"), worker("http://same-url"));
    commit_one(s, &old, "old history");
    let old_inflight = select_one(s, &old, "in flight", 0);
    commit_one(s, &rep, "new history");
    let rep_active = select_one(s, &rep, "active pending", 0);

    policy.on_worker_removed(&old);
    assert_eq!(matched(s, &old, &prompt("old history", 0)), 0);
    assert_eq!(matched(s, &rep, &prompt("new history", 0)), 11);
    assert_eq!(pending(s, &rep), 4);
    old_inflight.on_first_output();
    assert_eq!(pending(s, &rep), 4);
    assert_eq!(matched(s, &old, &prompt("in flight", 0)), 0);
    drop(rep_active);
    assert_eq!(pending(s, &rep), 0);

    for i in 0..8 {
        let tmp = worker(&format!("http://tmp-{i}"));
        policy.on_worker_removed(&tmp);
        assert_eq!(s.retired.read().len(), 2);
    }
    let old_s = std::slice::from_ref(&old);
    assert!(s
        .balance_least_inflight(old_s, "/v1/embeddings", None)
        .is_none());
    policy.on_worker_removed(&rep);
    assert_eq!((s.states.len(), s.trees.len()), (0, 0));

    let race = Arc::new(SMetricPolicy::new(test_config(1.0, None)));
    let rs = &race.state;
    for round in 0..256 {
        let ws = workers(&[&format!("http://race-{round}")]);
        let barrier = Arc::new(Barrier::new(2));
        let (p_bg, w_bg, b_bg) = (Arc::clone(&race), Arc::clone(&ws[0]), Arc::clone(&barrier));
        let remover = std::thread::spawn(move || {
            b_bg.wait();
            p_bg.on_worker_removed(&w_bg);
        });
        let req_p = prompt("hello retired worker", 20);
        barrier.wait();
        let selected = rs.select_prefill(&ws, &req_p, None, true, true);
        remover.join().unwrap();
        if let Some((_, guard)) = selected {
            guard.on_first_output();
        }
        assert!(rs.states.is_empty() && rs.trees.is_empty(), "round {round}");
        assert!(rs.select_prefill(&ws, &req_p, None, true, true).is_none());
    }
}

#[test]
fn chat_history_long_assistant_long_context_truncation_and_assistant_leading() {
    // 1. Turn 2 affinity survives a much longer assistant1 reply when w0 is loaded.
    let policy = SMetricPolicy::new(test_config(10.0, Some(1000.0)));
    let ws = workers(&["http://w0", "http://w1"]);
    let t1_b = json!({"model": "qwen3-8b", "messages": [
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "Summarize the project rules."}
    ]});
    let t1_in = make_input("/v1/chat/completions", Some(&t1_b), None);
    let p1 = extract_prompt(&t1_in).unwrap();
    let (idx1, g1) = select_lc(&policy, &ws, &t1_in);
    assert_eq!(idx1, 0);
    g1.unwrap().on_first_output();
    (0..2).for_each(|_| ws[0].increment_load());

    let t2_b = json!({"model": "qwen3-8b", "messages": [
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "Summarize the project rules."},
        {"role": "assistant", "content": "Very long generated assistant response. ".repeat(80)},
        {"role": "user", "content": "Give one example."}
    ]});
    let t2_in = make_input("/v1/chat/completions", Some(&t2_b), None);
    let p2 = extract_prompt(&t2_in).unwrap();
    assert!(p2.allow_cache_affinity && p2.est_hit_chars == p1.total_chars);
    assert_eq!(select_lc(&policy, &ws, &t2_in).0, 0);
    (0..2).for_each(|_| ws[0].decrement_load());

    // 2. Long context (> 2 * MAX_COMMIT_CHARS) keeps Turn 2 affinity while suppressing P90 samples.
    let long_p = SMetricPolicy::new(SMetricConfig {
        max_tree_size: 67_108_864,
        ..test_config(30.0, None)
    });
    let ls = &long_p.state;
    let lws = workers(&["http://long-w0", "http://long-w1"]);
    let long_doc = "L".repeat(MAX_COMMIT_CHARS * 2 + 4096);
    let lp1 = extract_chat(&json!({"model": "qwen3-8b", "messages": [
        {"role": "system", "content": long_doc},
        {"role": "user", "content": "Summarize section 1."}
    ]}))
    .unwrap();
    assert!(lp1.total_chars > MAX_COMMIT_CHARS * 2 && !lp1.allow_cache_affinity);
    assert_eq!(lp1.text.chars().count(), MAX_COMMIT_CHARS);

    let (lidx1, lg1) = ls.select_prefill(&lws, &lp1, None, true, true).unwrap();
    assert_eq!((lidx1, lg1.inner.sample_rate), (0, false));
    lg1.backdate_for_test(Duration::from_millis(20));
    lg1.on_first_output();
    assert_eq!(
        (matched(ls, &lws[0], &lp1), sample_count(ls, &lws[0])),
        (MAX_COMMIT_CHARS, 0)
    );

    (0..2).for_each(|_| lws[0].increment_load());
    let lp2 = extract_chat(&json!({"model": "qwen3-8b", "messages": [
        {"role": "system", "content": long_doc},
        {"role": "user", "content": "Summarize section 1."},
        {"role": "assistant", "content": "Summary of section 1."},
        {"role": "user", "content": "Now summarize section 2."}
    ]}))
    .unwrap();
    assert!(lp2.allow_cache_affinity && lp2.est_hit_chars == lp1.total_chars);
    assert_eq!(lp2.text.chars().count(), MAX_COMMIT_CHARS);
    for _ in 0..RATE_MIN_SAMPLES {
        let (lidx2, lg2) = ls.select_prefill(&lws, &lp2, None, true, true).unwrap();
        assert_eq!((lidx2, lg2.inner.sample_rate), (0, false));
        lg2.backdate_for_test(Duration::from_millis(5));
        lg2.on_first_output();
    }
    let st0 = worker_state(ls, &lws[0]).unwrap();
    assert_eq!(st0.rates.lock().samples.len(), 0);
    assert_eq!(st0.rates.lock().rate, None);
    (0..2).for_each(|_| lws[0].decrement_load());

    // 3. Assistant-leading chat (bare or with tools/functions) disables affinity; `history > 0.0` guard holds.
    let tools = json!([{"type": "function", "function": {"name": "ping"}}]);
    let fns = json!([{"name": "ping", "parameters": {"type": "object"}}]);
    let asst =
        json!([{"role": "assistant", "content": "prior"}, {"role": "user", "content": "next"}]);
    for body in [
        json!({"messages": asst}),
        json!({"tools": tools, "messages": asst}),
        json!({"functions": fns, "messages": asst}),
    ] {
        let p = extract_chat(&body).unwrap();
        assert_eq!((p.est_hit_chars, p.allow_cache_affinity), (0, false));
    }
    let seed = prompt("shared prefix bytes", 19);
    commit_one(&policy.state, &ws[1], &seed.text);
    ws[1].increment_load();
    let zero_hist = RoutingPrompt {
        est_hit_chars: 0,
        allow_cache_affinity: true,
        ..seed
    };
    assert_eq!(pick(&policy.state, &ws, &zero_hist), 0);
    ws[1].decrement_load();
}

#[test]
fn on_cache_flushed_clears_warm_affinity_skips_stale_commits_and_preserves_pending() {
    let policy = SMetricPolicy::new(test_config(10.0, Some(1000.0)));
    let s = &policy.state;
    let ws = workers(&["http://w0", "http://w1"]);
    let p = prompt("warm shared conversation history", 32);

    commit_one(s, &ws[1], &p.text);
    ws[1].increment_load();
    assert_eq!(matched(s, &ws[1], &p), p.text.len());
    assert_eq!(pick(s, &ws, &p), 1);

    let pre_p = prompt("pre-flush uncached payload", 0);
    let pre_guard = select_one(s, &ws[1], &pre_p.text, 0);
    let inflight = track(s, &ws[1], 77);
    let expected_pending = 77 + pre_guard.inner.work;
    assert!(pre_guard.inner.work > 0 && pending(s, &ws[1]) == expected_pending);

    let epoch_before = s.flush_epoch.load(Ordering::Acquire);
    policy.on_cache_flushed();
    assert_eq!(s.flush_epoch.load(Ordering::Acquire), epoch_before + 1);
    assert_eq!(s.trees.len(), 0);
    assert_eq!(matched(s, &ws[1], &p), 0);
    assert_eq!(pending(s, &ws[1]), expected_pending);

    pre_guard.on_first_output();
    pre_guard.on_complete(true);
    assert_eq!(pending(s, &ws[1]), 77);
    assert_eq!(s.trees.len(), 0);
    assert_eq!(matched(s, &ws[1], &pre_p), 0);

    let (picked, post_guard) = s.select_prefill(&ws, &p, None, true, true).unwrap();
    assert_eq!(picked, 0);
    post_guard.on_first_output();
    assert_eq!(matched(s, &ws[0], &p), p.total_chars);

    drop(inflight);
    assert_eq!(pending(s, &ws[1]), 0);
    ws[1].decrement_load();
}

#[test]
fn tree_cap_headroom_concurrent_commit_and_background_eviction() {
    // 1. `MAX_COMMIT_CHARS` cap with multi-byte UTF-8 never panics or spawns eviction when disabled.
    let large = SMetricPolicy::new(SMetricConfig {
        max_tree_size: MAX_COMMIT_CHARS + 10_000,
        ..test_config(10.0, Some(10_000.0))
    });
    let w_cap = worker("http://cap-worker");
    let big_p = prompt(&"é".repeat(MAX_COMMIT_CHARS + 512), 0);
    commit_prompt(&large.state, &w_cap, &big_p);
    assert_eq!(matched(&large.state, &w_cap, &big_p), MAX_COMMIT_CHARS);
    assert!(!has_eviction_thread(&large.state));

    // 2. `eviction_interval_secs == 0`: non-destructive cap & concurrent `commit_lock` enforcement.
    let bound = tree_policy(MIN_MAX_TREE_SIZE, 0);
    let bs = &bound.state;
    let (w0, w1) = (worker("http://budget-w0"), worker("http://budget-w1"));
    let warm_w0 = prompt(&format!("warm-w0-{}", "a".repeat(140)), 0);
    let warm_w1 = prompt(&format!("warm-w1-{}", "b".repeat(140)), 0);
    commit_one(bs, &w0, &warm_w0.text);
    commit_one(bs, &w1, &warm_w1.text);
    for i in 0..30 {
        commit_one(bs, &w0, &format!("distinct-{i:02}-{}", "z".repeat(110)));
        assert!(tenant_chars(bs, &w0) <= MIN_MAX_TREE_SIZE);
    }
    assert_eq!(matched(bs, &w0, &warm_w0), warm_w0.total_chars);
    assert_eq!(matched(bs, &w1, &warm_w1), warm_w1.total_chars);
    assert!(!has_eviction_thread(bs));

    let conc = Arc::new(tree_policy(MIN_MAX_TREE_SIZE, 0));
    let wc = worker("http://concurrent-cap");
    let stc = conc.state.get_or_create_state(&wc);
    let epoch = conc.state.flush_epoch.load(Ordering::Acquire);
    let bar = Arc::new(Barrier::new(8));
    let threads: Vec<_> = (0..8)
        .map(|tid| {
            let (st, b) = (Arc::clone(&stc), Arc::clone(&bar));
            std::thread::spawn(move || {
                let key = format!("0chat\0t{tid}-{}", "q".repeat(150));
                b.wait();
                st.commit_prefix(epoch, &key);
            })
        })
        .collect();
    threads.into_iter().for_each(|t| t.join().unwrap());
    let conc_chars = tenant_chars(&conc.state, &wc);
    assert!(conc_chars > 0 && conc_chars <= MIN_MAX_TREE_SIZE);

    // 3. Steady-state 20,000 repeated commits preserve warm prefixes on both workers.
    let steady = tree_policy(67_108_864, 0);
    let ss = &steady.state;
    let (sw0, sw1) = (worker("http://steady-w0"), worker("http://steady-w1"));
    let sw_p0 = prompt("precious warm prefix on steady worker zero", 0);
    let sw_p1 = prompt("precious warm prefix on steady worker one", 0);
    commit_one(ss, &sw0, &sw_p0.text);
    commit_one(ss, &sw1, &sw_p1.text);
    let st0 = ss.get_or_create_state(&sw0);
    let sepoch = ss.flush_epoch.load(Ordering::Acquire);
    for i in 0..20_000 {
        st0.commit_prefix(sepoch, &format!("0chat\0steady-{:03}", i % 128));
    }
    assert_eq!(matched(ss, &sw0, &sw_p0), sw_p0.total_chars);
    assert_eq!(matched(ss, &sw1, &sw_p1), sw_p1.total_chars);

    // 4. Deterministic 2x headroom cap when eviction lags (`test_set_eviction_running(true)`).
    let lagging = tree_policy(MIN_MAX_TREE_SIZE, 3600);
    let ls = &lagging.state;
    ls.test_set_eviction_running(true);
    let wl = worker("http://headroom-worker");
    let warm = prompt(&format!("warm-{}", "a".repeat(150)), 0);
    let second = prompt(&format!("more-{}", "b".repeat(150)), 0);
    let overflow = prompt(&format!("over-{}", "c".repeat(210)), 0);

    commit_one(ls, &wl, &warm.text);
    assert!(tenant_chars(ls, &wl) <= MIN_MAX_TREE_SIZE);
    commit_one(ls, &wl, &second.text);
    let after_second = tenant_chars(ls, &wl);
    assert!(after_second > MIN_MAX_TREE_SIZE && after_second <= MIN_MAX_TREE_SIZE * 2);

    commit_one(ls, &wl, &overflow.text);
    assert!(matched(ls, &wl, &overflow) == 0 && tenant_chars(ls, &wl) == after_second);
    for i in 0..20 {
        commit_one(ls, &wl, &format!("flood-{i:02}-{}", "z".repeat(200)));
        assert!(tenant_chars(ls, &wl) <= MIN_MAX_TREE_SIZE * 2);
    }
    assert_eq!(matched(ls, &wl, &warm), warm.total_chars);
    assert_eq!(matched(ls, &wl, &second), second.total_chars);

    // 5. Real eviction thread: lazy spawn, post-insert immediate wake, periodic eviction, prompt Drop.
    let waking = tree_policy(MIN_MAX_TREE_SIZE, 3600);
    let wks = &waking.state;
    assert!(!has_eviction_thread(wks));
    let w2 = worker("http://waking-worker");
    commit_one(wks, &w2, &warm.text);
    assert!(has_eviction_thread(wks));
    // Second insert crosses `MIN_MAX_TREE_SIZE` and wakes the 3600s eviction thread immediately.
    commit_one(wks, &w2, &second.text);
    assert!(wait_until(Duration::from_secs(5), || tenant_chars(
        wks, &w2
    )
        <= MIN_MAX_TREE_SIZE));
    assert!(tenant_chars(wks, &w2) > 0 && matched(wks, &w2, &second) == second.total_chars);

    let periodic = tree_policy(MIN_MAX_TREE_SIZE, 1);
    let ps = &periodic.state;
    let wp = worker("http://periodic-worker");
    ps.test_insert_raw_for_eviction(&wp, &prompt(&"x".repeat(320), 0));
    assert!(tenant_chars(ps, &wp) > MIN_MAX_TREE_SIZE);
    assert!(wait_until(Duration::from_secs(4), || tenant_chars(ps, &wp)
        <= MIN_MAX_TREE_SIZE));

    let handle = wks.eviction.handle.lock().take().expect("spawned");
    let drop_start = Instant::now();
    drop(waking);
    assert!(wait_until(Duration::from_secs(5), || handle.is_finished()));
    handle.join().unwrap();
    assert!(drop_start.elapsed() < Duration::from_secs(5));
}

#[tokio::test]
async fn drop_inside_tokio_runtime_signals_eviction_thread_without_blocking() {
    let policy = tree_policy(1000, 3600);
    let w = worker("http://tokio-drop-worker");
    commit_one(&policy.state, &w, "lazy spawn in tokio");
    assert!(has_eviction_thread(&policy.state));
    let start = Instant::now();
    drop(policy);
    assert!(start.elapsed() < Duration::from_secs(1));
}

#[test]
fn debug_formatting_does_not_recurse_on_tree_or_leak_prompt_text() {
    let policy = SMetricPolicy::new(test_config(10.0, Some(1000.0)));
    let w = worker("http://debug-worker");
    let ws = std::slice::from_ref(&w);

    let b1 = json!({"prompt": "prefix SECRET_PROMPT_SENTINEL suffix"});
    admit(&policy, ws, &make_input("/v1/completions", Some(&b1), None)).on_first_output();
    let b2 = json!({"prompt": "prefix SECRET_PROMPT_SENTINEL_2 suffix"});
    let guard = admit(&policy, ws, &make_input("/v1/completions", Some(&b2), None));
    let st = worker_state(&policy.state, &w).unwrap();

    let (g_dbg, p_dbg) = (format!("{guard:?}"), format!("{policy:?}"));
    let s_dbg = format!("{st:?}");
    for rendered in [&g_dbg, &p_dbg, &s_dbg] {
        assert!(!rendered.contains("SECRET_PROMPT_SENTINEL"));
        assert!(!rendered.contains("SECRET_PROMPT_SENTINEL_2"));
    }
    assert!(g_dbg.contains("has_commit_text: Some(true)"));
    assert!(p_dbg.contains("tracked_workers: 1") && p_dbg.contains("model_trees: 1"));
}
