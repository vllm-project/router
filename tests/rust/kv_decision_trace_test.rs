#![cfg(all(feature = "cpu", feature = "ready"))]

//! CPU-only observations of real router dispatches, using local HTTP/gRPC workers.

mod common;
#[path = "common/grpc_frontend_fixture.rs"]
mod fixture;
#[path = "common/grpc_kv_fixture.rs"]
mod kv_fixture;

use std::collections::BTreeSet;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::{
    body::Body,
    extract::ConnectInfo,
    http::{header, HeaderMap, HeaderValue, Method, Request, StatusCode, Uri},
    response::{IntoResponse, Response},
    Json, Router,
};
use common::mock_vllm_rs::{MockVllmRs, MockVllmRsServer};
use opentelemetry::{
    trace::{SpanKind, TraceId, TracerProvider as _},
    Value as OtelValue,
};
use opentelemetry_sdk::{
    export::trace::SpanData, testing::trace::InMemorySpanExporter, trace::TracerProvider,
};
use serde_json::{json, Value};
use tower::ServiceExt;
use tower_http::trace::MakeSpan;
use tracing::Instrument;
use tracing_subscriber::layer::SubscriberExt;
use vllm_router_rs::{
    config::{KvConnector, PolicyConfig, RouterConfig, RoutingMode},
    middleware::RequestSpan,
    otel_http::{self, ClientRequestOptions},
    otel_trace::{self, PreparedOtel},
    routers::{RouterFactory, RouterTrait},
};

type HttpCalls = Arc<Mutex<Vec<(Value, String)>>>;

#[test]
fn public_stage_decision_keeps_its_original_fields() {
    use vllm_router_rs::routers::http::pd_types::{PdEndpoint, StageDecision};

    let decision = StageDecision {
        fallback_reason: None,
        credited_prefix_tokens: Some(16),
        worker_index: 1,
        endpoint: PdEndpoint {
            http_url: "http://worker.invalid".into(),
            dp_rank: None,
        },
        score: Some(1.0),
        new_prefill_tokens: Some(1),
        affinity_outcome: None,
        affinity: None,
    };
    let StageDecision {
        fallback_reason,
        credited_prefix_tokens,
        worker_index,
        endpoint,
        score,
        new_prefill_tokens,
        affinity_outcome,
        affinity,
    } = decision;
    assert_eq!(
        (worker_index, endpoint.dp_rank, score),
        (1, None, Some(1.0))
    );
    assert_eq!(
        (credited_prefix_tokens, new_prefill_tokens),
        (Some(16), Some(1))
    );
    assert!(fallback_reason.is_none() && affinity_outcome.is_none() && affinity.is_none());
}

/// This external-crate test intentionally uses only public data and observation
/// APIs. It must not need an unrelated built-in policy to obtain a trace handle.
#[test]
fn public_selection_and_estimate_keep_their_original_fields() {
    use vllm_router_rs::kv_decision::{
        KvDecisionOutcome, KvDecisionReceipt, KvDecisionStage, KvDecisionTrace,
    };
    use vllm_router_rs::kv_index::RoutableTarget;
    use vllm_router_rs::policies::{CostComponents, CostDecision, KvSelectionReceipt};

    // Facts supplied by this custom selection fixture, not a backend-reuse claim.
    let input_tokens = 12_u64;
    let candidates = [(2_u64, 3_usize), (8_u64, 1_usize)];
    let (worker_index, &(credited, active)) = candidates
        .iter()
        .enumerate()
        .min_by_key(|(_, (credit, load))| (input_tokens - credit) * (*load as u64 + 1))
        .unwrap();
    let new_prefill_tokens = input_tokens - credited;
    let mut facts = KvDecisionReceipt::new(
        KvDecisionStage::Regular,
        KvDecisionOutcome::PrefixCost,
        worker_index,
        Some(credited),
        Some(new_prefill_tokens),
        std::time::Instant::now(),
    );
    facts.overhead_micros = 17;
    let trace = KvDecisionTrace::new(facts);
    let selection = KvSelectionReceipt {
        worker_index,
        new_prefill_tokens,
        decision: CostDecision {
            target: RoutableTarget {
                instance_id: "<TEST_ENGINE_EXTERNAL_SELECTION>".into(),
                dp_rank: 0,
            },
            cost: new_prefill_tokens as f64 * (active + 1) as f64,
            components: CostComponents {
                ptoken: new_prefill_tokens,
                batchsize: active + 1,
            },
        },
        slot: None,
    };
    let KvSelectionReceipt {
        worker_index,
        new_prefill_tokens,
        decision,
        slot,
    } = selection;
    assert_eq!(worker_index, 1);
    assert_eq!(trace.receipt, facts);
    assert_eq!(decision.components.ptoken, 4);
    assert!(slot.is_none());
    use vllm_router_rs::policies::PrefillWorkEstimate;
    let estimate = PrefillWorkEstimate {
        new_prefill_tokens,
        placement_verified: true,
    };
    let PrefillWorkEstimate {
        new_prefill_tokens,
        placement_verified,
    } = estimate;
    assert!(placement_verified);
    assert_eq!(new_prefill_tokens, 4);
}

#[test]
fn external_provider_can_build_and_read_nonempty_matches() {
    use vllm_router_rs::kv_index::{
        MatchLookup, ObservedMatches, RoutableTarget, StorageTier, TierMatch,
    };

    let hit = TierMatch {
        target: RoutableTarget {
            instance_id: "external".into(),
            dp_rank: 0,
        },
        tier: StorageTier::Device,
        segments: vec![(0, 2)],
    };
    let observed = ObservedMatches {
        matches: MatchLookup::from(vec![hit]),
        available: false,
    };
    assert_eq!(observed.matches.hits()[0].segments, [(0, 2)]);
}

struct VerifiedEmpty(AtomicUsize);
impl vllm_router_rs::kv_index::TieredMatchProvider for VerifiedEmpty {
    fn observed_matches_with_cache<'a>(
        &self,
        _: &'a [u32],
        _: u32,
        _: Option<&str>,
        _: u32,
        _: &mut vllm_router_rs::kv_index::RequestHashCache<'a>,
    ) -> vllm_router_rs::kv_index::ObservedMatches {
        self.0.fetch_add(1, Ordering::Relaxed);
        vllm_router_rs::kv_index::ObservedMatches {
            matches: Default::default(),
            available: true,
        }
    }
}

struct HttpWorker {
    url: String,
    calls: HttpCalls,
    connections: Arc<Mutex<Vec<(String, SocketAddr)>>>,
    task: tokio::task::JoinHandle<()>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HttpPreparation {
    Direct,
    Render,
    TokenizeFallback,
}

impl Drop for HttpWorker {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl HttpWorker {
    async fn spawn(prefill: bool, push: bool, fail: bool) -> Self {
        Self::spawn_with_preparation(prefill, push, fail, HttpPreparation::Direct).await
    }

    async fn spawn_with_preparation(
        prefill: bool,
        push: bool,
        fail: bool,
        preparation: HttpPreparation,
    ) -> Self {
        Self::spawn_with_routes(prefill, push, fail, preparation, Router::new()).await
    }

    async fn spawn_with_routes(
        prefill: bool,
        push: bool,
        fail: bool,
        preparation: HttpPreparation,
        routes: Router,
    ) -> Self {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let recorded = calls.clone();
        let connections = Arc::new(Mutex::new(Vec::new()));
        let observed = connections.clone();
        let handler = move |ConnectInfo(peer): ConnectInfo<SocketAddr>,
                            uri: Uri,
                            headers: HeaderMap,
                            body: Body| {
            let calls = recorded.clone();
            let connections = observed.clone();
            async move {
                connections
                    .lock()
                    .unwrap()
                    .push((uri.path().to_owned(), peer));
                let path = uri.path();
                if matches!(path, "/start_profile" | "/stop_profile") {
                    return StatusCode::NO_CONTENT.into_response();
                }
                let mut response = worker_response(
                    path,
                    headers,
                    body,
                    calls,
                    preparation,
                    (prefill, push, fail),
                )
                .await;
                // Keep generation and explicit preprocessing requests alive.
                let preprocessing = path.ends_with("/render") || path.ends_with("/tokenize");
                if !path.ends_with("/v1/completions") {
                    let value = if preprocessing && preparation != HttpPreparation::Direct {
                        "keep-alive"
                    } else {
                        "close"
                    };
                    response
                        .headers_mut()
                        .insert(header::CONNECTION, HeaderValue::from_static(value));
                }
                response
            }
        };
        let app = routes.fallback(handler);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let task = tokio::spawn(async move {
            axum::serve(
                listener,
                app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await
            .unwrap();
        });
        Self {
            url,
            calls,
            connections,
            task,
        }
    }

    fn assert_first_generation_uses_a_cold_connection(&self) {
        let connections = self.connections.lock().unwrap();
        let generation = connections
            .iter()
            .position(|(path, _)| path.ends_with("/v1/completions"))
            .expect("a generation request");

        let (_, peer) = &connections[generation];
        assert!(
            connections[..generation]
                .iter()
                .all(|(_, previous)| previous != peer),
            "generation must not reuse a startup connection: {connections:?}"
        );
        assert!(
            connections[..generation]
                .iter()
                .all(|(path, _)| !path.ends_with("/render") && !path.ends_with("/tokenize")),
            "the token-ID fixture must not warm a preprocessing connection"
        );
    }

    fn assert_preparation_uses_a_cold_kept_connection(&self, tokenize_fallback: bool) {
        let connections = self.connections.lock().unwrap();
        let render = connections
            .iter()
            .position(|(path, _)| path.ends_with("/render"))
            .expect("a real render request");
        let generation = connections
            .iter()
            .position(|(path, _)| path.ends_with("/v1/completions"))
            .expect("a generation request");
        assert!(render < generation);
        assert_eq!(
            connections[..generation]
                .iter()
                .filter(|(path, _)| path.ends_with("/render"))
                .count(),
            1
        );
        let peer = connections[render].1;
        assert!(connections[..render]
            .iter()
            .all(|(_, earlier)| *earlier != peer));
        // Both preprocessing responses explicitly stay keepalive. The client
        // may reuse that socket or choose another pooled connection for generation.
        let tokenize = connections[..generation]
            .iter()
            .position(|(path, _)| path.ends_with("/tokenize"));
        assert_eq!(
            connections[..generation]
                .iter()
                .filter(|(path, _)| path.ends_with("/tokenize"))
                .count(),
            if tokenize_fallback { 1 } else { 0 }
        );
        if tokenize_fallback {
            let tokenize = tokenize.expect("404 render falls back to tokenize");
            assert!(render < tokenize && tokenize < generation);
        } else {
            assert!(tokenize.is_none());
        }
    }
}

async fn worker_response(
    path: &str,
    headers: HeaderMap,
    body: Body,
    calls: HttpCalls,
    preparation: HttpPreparation,
    (prefill, push, fail): (bool, bool, bool),
) -> Response {
    if path.ends_with("/health") {
        return "ok".into_response();
    }
    if path.ends_with("/get_model_info") {
        return Json(json!({"model_path":"trace-model"})).into_response();
    }
    if path.ends_with("/v1/models") {
        return Json(json!({"data":[{"id":"trace-model"}]})).into_response();
    }
    if path.ends_with("/render") || path.ends_with("/tokenize") {
        if path.ends_with("/render") && preparation == HttpPreparation::TokenizeFallback {
            return StatusCode::NOT_FOUND.into_response();
        }
        return Json(json!({"token_ids":[1,2,3,4],"tokens":[1,2,3,4],"count":4})).into_response();
    }
    if !path.ends_with("/v1/completions") {
        return StatusCode::NOT_FOUND.into_response();
    }
    let bytes = axum::body::to_bytes(body, 1024 * 1024).await.unwrap();
    let request: Value = serde_json::from_slice(&bytes).unwrap();
    calls.lock().unwrap().push((
        request,
        headers
            .get("traceparent")
            .and_then(|h| h.to_str().ok())
            .unwrap_or_default()
            .to_owned(),
    ));
    if fail {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    }
    let mut response = json!({"choices":[{"text":"ok","index":0,"finish_reason":"stop"}],
                    "usage":{"prompt_tokens":4,"completion_tokens":1,"total_tokens":5}});
    if prefill {
        response["kv_transfer_params"] = json!({"remote_engine_id":"P",
                        "remote_block_ids":[[1]],"do_remote_prefill":true,"do_remote_decode":false});
        if push {
            response["kv_transfer_params"]["remote_host"] = json!("127.0.0.1");
            response["kv_transfer_params"]["remote_port"] = json!(9100);
            response["kv_transfer_params"]["transfer_mode"] = json!("push");
        }
    }
    Json(response).into_response()
}

fn kv_policy() -> PolicyConfig {
    serde_json::from_value(json!({"type":"kv_aware"})).unwrap()
}

fn config(mode: RoutingMode) -> RouterConfig {
    RouterConfig {
        mode,
        policy: kv_policy(),
        kv_connector: KvConnector::Nixl,
        disable_retries: true,
        disable_circuit_breaker: true,
        worker_startup_timeout_secs: 3,
        ..Default::default()
    }
}

fn pd_mode(prefill: &str, decode: &str) -> RoutingMode {
    RoutingMode::VllmPrefillDecode {
        prefill_urls: vec![(prefill.into(), None)],
        decode_urls: vec![decode.into()],
        prefill_policy: None,
        decode_policy: None,
        discovery_address: None,
    }
}

fn payload(model: &str) -> Value {
    json!({"model":model,"prompt":[1,2,3,4],"add_special_tokens":false,
        "max_tokens":2,"stream":false})
}

fn traceparent(id: u64) -> String {
    format!("00-{id:032x}-1234567890abcdef-01")
}

async fn route(app: Router, body: Value, id: u64) -> Response {
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .header("traceparent", traceparent(id))
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let (parts, body) = response.into_parts();
    let bytes = axum::body::to_bytes(body, 1024 * 1024).await.unwrap();
    tokio::task::yield_now().await;
    Response::from_parts(parts, Body::from(bytes))
}

fn attribute<'a>(span: &'a SpanData, key: &str) -> &'a OtelValue {
    &span
        .attributes
        .iter()
        .find(|kv| kv.key.as_str() == key)
        .unwrap_or_else(|| panic!("missing {key} on {}", span.name))
        .value
}

fn assert_numeric_export_boundaries(exporter: &InMemorySpanExporter) {
    use vllm_router_rs::kv_decision::{
        KvDecisionOutcome, KvDecisionReceipt, KvDecisionStage, KvDecisionTrace,
    };

    let export = |facts: KvDecisionReceipt| {
        let before = exporter.get_finished_spans().unwrap().len();
        let trace = KvDecisionTrace::new(facts);
        assert_eq!(trace.receipt, facts, "observation preserves unsigned facts");
        let json = serde_json::to_value(trace.receipt).unwrap();
        assert_eq!(json["credited_tokens"].as_u64(), facts.credited_tokens);
        assert_eq!(
            json["new_prefill_tokens"].as_u64(),
            facts.new_prefill_tokens
        );
        assert_eq!(
            json["overhead_micros"].as_u64(),
            Some(facts.overhead_micros)
        );
        drop(trace);
        let mut spans = exporter.get_finished_spans().unwrap();
        assert_eq!(spans.len(), before + 1);
        let span = spans.pop().unwrap();
        assert_eq!(span.name, "kv_route");
        span
    };
    let mut zero = KvDecisionReceipt::new(
        KvDecisionStage::Regular,
        KvDecisionOutcome::NoReusablePrefix,
        0,
        Some(0),
        Some(0),
        std::time::Instant::now(),
    );
    zero.limiting_group = Some(0);
    zero.overhead_micros = 0;
    let signed_max = u64::try_from(i64::MAX).unwrap();
    let (signed_target, signed_target_value) = match usize::try_from(signed_max) {
        Ok(index) => (index, OtelValue::I64(i64::MAX)),
        Err(_) => (0, OtelValue::I64(0)),
    };
    let first_unsigned = signed_max + 1;
    let (first_unsigned_target, first_unsigned_target_value) = match usize::try_from(first_unsigned)
    {
        Ok(index) => (index, OtelValue::String("9223372036854775808".into())),
        Err(_) => (0, OtelValue::I64(0)),
    };
    let max_target_value = match i64::try_from(usize::MAX) {
        Ok(index) => OtelValue::I64(index),
        Err(_) => OtelValue::String(usize::MAX.to_string().into()),
    };
    for (facts, numeric, target, group) in [
        (
            zero,
            OtelValue::I64(0),
            OtelValue::I64(0),
            OtelValue::I64(0),
        ),
        (
            {
                let mut value = zero;
                value.credited_tokens = Some(signed_max);
                value.new_prefill_tokens = Some(signed_max);
                value.limiting_group = Some(u32::MAX);
                value.target_index = signed_target;
                value.overhead_micros = signed_max;
                value
            },
            OtelValue::I64(i64::MAX),
            signed_target_value,
            OtelValue::I64(i64::from(u32::MAX)),
        ),
        (
            {
                let mut value = zero;
                value.credited_tokens = Some(first_unsigned);
                value.new_prefill_tokens = Some(first_unsigned);
                value.limiting_group = Some(u32::MAX);
                value.target_index = first_unsigned_target;
                value.overhead_micros = first_unsigned;
                value
            },
            OtelValue::String("9223372036854775808".into()),
            first_unsigned_target_value,
            OtelValue::I64(i64::from(u32::MAX)),
        ),
        (
            {
                let mut value = zero;
                value.credited_tokens = Some(u64::MAX);
                value.new_prefill_tokens = Some(u64::MAX);
                value.limiting_group = Some(u32::MAX);
                value.target_index = usize::MAX;
                value.overhead_micros = u64::MAX;
                value
            },
            OtelValue::String("18446744073709551615".into()),
            max_target_value,
            OtelValue::I64(i64::from(u32::MAX)),
        ),
    ] {
        let span = export(facts);
        for field in ["credited_tokens", "new_prefill_tokens", "overhead_micros"] {
            assert_eq!(attribute(&span, field), &numeric, "{field}: {facts:?}");
        }
        assert_eq!(attribute(&span, "target_index"), &target);
        assert_eq!(attribute(&span, "limiting_group"), &group);
    }
    let unavailable = {
        let mut value = zero;
        value.outcome = KvDecisionOutcome::MissingTokens;
        value.credited_tokens = None;
        value.new_prefill_tokens = None;
        value.limiting_group = None;
        value
    };
    let span = export(unavailable);
    for field in ["credited_tokens", "new_prefill_tokens", "limiting_group"] {
        assert_eq!(
            attribute(&span, field),
            &OtelValue::String("unavailable".into())
        );
    }
    assert_eq!(attribute(&span, "target_index"), &OtelValue::I64(0));
    assert_eq!(attribute(&span, "overhead_micros"), &OtelValue::I64(0));

    // An enabled global OTel switch can still have a filtered tracing span.
    let before = exporter.get_finished_spans().unwrap().len();
    tracing::subscriber::with_default(
        tracing_subscriber::registry().with(tracing_subscriber::filter::LevelFilter::OFF),
        || {
            let facts = {
                let mut value = zero;
                value.credited_tokens = Some(u64::MAX);
                value.new_prefill_tokens = Some(u64::MAX);
                value.target_index = usize::MAX;
                value.overhead_micros = u64::MAX;
                value
            };
            assert_eq!(KvDecisionTrace::new(facts).receipt, facts);
        },
    );
    assert_eq!(exporter.get_finished_spans().unwrap().len(), before);
}

fn assert_decisions(exporter: &InMemorySpanExporter, id: u64, stages: &[&str]) -> Vec<SpanData> {
    assert_decisions_and_dispatches(exporter, id, stages, stages)
}

fn assert_decisions_and_dispatches(
    exporter: &InMemorySpanExporter,
    id: u64,
    stages: &[&str],
    dispatched: &[&str],
) -> Vec<SpanData> {
    let trace_id = TraceId::from_hex(&format!("{id:032x}")).unwrap();
    let finished = exporter.get_finished_spans().unwrap();
    // These are completed SpanData values, not live span handles. Keep one
    // snapshot for both assertions and failure diagnostics.
    let spans: Vec<_> = finished
        .iter()
        .filter(|span| span.span_context.trace_id() == trace_id)
        .cloned()
        .collect();
    let root = spans
        .iter()
        .find(|span| span.span_kind == SpanKind::Server)
        .unwrap_or_else(|| {
            let summarize = |spans: &[SpanData]| {
                spans
                    .iter()
                    .map(|span| {
                        let field = |key| {
                            span.attributes
                                .iter()
                                .find(|attribute| attribute.key.as_str() == key)
                                .map(|attribute| attribute.value.to_string())
                        };
                        (
                            span.name.to_string(),
                            format!("{:?}", span.span_kind),
                            span.span_context.trace_id().to_string(),
                            span.span_context.span_id().to_string(),
                            span.parent_span_id.to_string(),
                            field("stage"),
                            field("outcome"),
                        )
                    })
                    .collect::<Vec<_>>()
            };
            panic!(
                "request span missing: id={id}, stages={stages:?}, otel_enabled={}, \
                 initial_finished_total={}, columns=(name,kind,trace_id,span_id,parent_id,stage,outcome), \
                 matching={:?}, all_finished={:?}",
                otel_trace::is_otel_enabled(),
                finished.len(),
                summarize(&spans),
                summarize(&finished),
            )
        });
    let routes: Vec<_> = spans
        .iter()
        .filter(|span| span.name == "kv_route")
        .collect();
    assert_eq!(
        routes.len(),
        stages.len(),
        "one receipt per actual selection: {spans:?}"
    );
    let fields: BTreeSet<_> = [
        "policy",
        "stage",
        "outcome",
        "credited_tokens",
        "new_prefill_tokens",
        "limiting_group",
        "target_index",
        "source_state",
        "overhead_micros",
    ]
    .into_iter()
    .collect();
    for stage in stages {
        let decision = routes
            .iter()
            .find(|span| attribute(span, "stage").to_string() == *stage)
            .expect("stage decision");
        assert_eq!(decision.parent_span_id, root.span_context.span_id());
        let application_attributes: Vec<_> = decision
            .attributes
            .iter()
            .map(|kv| kv.key.as_str())
            .filter(|key| {
                !key.starts_with("code.")
                    && !key.starts_with("thread.")
                    && !matches!(*key, "busy_ns" | "idle_ns")
            })
            .collect();
        for field in &fields {
            assert_eq!(
                application_attributes
                    .iter()
                    .filter(|key| *key == field)
                    .count(),
                1,
                "each application attribute occurs once: {field} on {decision:?}"
            );
        }
        let application_fields: BTreeSet<_> = application_attributes.into_iter().collect();
        assert_eq!(application_fields, fields);
        assert_eq!(attribute(decision, "policy").to_string(), "kv_aware");
        assert_eq!(attribute(decision, "target_index"), &OtelValue::I64(0));
        assert_eq!(
            attribute(decision, "source_state").to_string(),
            "unavailable"
        );
        assert_eq!(
            attribute(decision, "limiting_group").to_string(),
            "unavailable"
        );
        let dispatch_name = if *stage == "decode" {
            "decode_dispatch"
        } else {
            "prefill_dispatch"
        };
        let dispatches: Vec<_> = spans
            .iter()
            .filter(|span| {
                span.name == dispatch_name && span.parent_span_id == decision.span_context.span_id()
            })
            .collect();
        assert_eq!(
            dispatches.len(),
            usize::from(dispatched.contains(stage)),
            "unexpected dispatch count under the {stage} decision"
        );
    }
    spans
}

fn assert_http_dispatch(spans: &[SpanData], worker: &HttpWorker, stage: &str) {
    let calls = worker.calls.lock().unwrap();
    let parent = &calls.last().unwrap().1;
    let backend_parent = parent.split('-').nth(2).expect("backend traceparent");
    let transport = spans
        .iter()
        .find(|span| span.span_context.span_id().to_string() == backend_parent)
        .expect("backend parent is the actual exported HTTP transport span");
    assert_eq!(transport.span_kind, SpanKind::Client);
    let dispatch = spans
        .iter()
        .find(|span| span.span_context.span_id() == transport.parent_span_id)
        .expect("transport dispatch parent");
    assert!(
        dispatch.start_time <= transport.start_time && dispatch.end_time >= transport.end_time,
        "{stage} dispatch must cover the HTTP send"
    );
    assert_eq!(
        dispatch.name,
        if stage == "decode" {
            "decode_dispatch"
        } else {
            "prefill_dispatch"
        }
    );
    let decision = spans
        .iter()
        .find(|span| span.span_context.span_id() == dispatch.parent_span_id)
        .expect("dispatch decision parent");
    assert_eq!(attribute(decision, "stage").to_string(), stage);
}

/// A real pending send must be cancelled when its owning caller is dropped.
async fn assert_http_cancellation_before_headers(exporter: &InMemorySpanExporter, id: u64) {
    use tokio::io::AsyncReadExt;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (received_tx, received_rx) = tokio::sync::oneshot::channel();
    let (closed_tx, closed_rx) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.unwrap();
        let mut headers = Vec::new();
        let mut chunk = [0; 1024];
        while !headers.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
            let count = stream.read(&mut chunk).await.unwrap();
            assert!(count > 0, "the request headers must reach the worker");
            headers.extend_from_slice(&chunk[..count]);
            assert!(headers.len() < 16384);
        }
        received_tx
            .send(String::from_utf8(headers).unwrap())
            .unwrap();
        // Keep response headers blocked until the caller cancels. A detached
        // send would leave this read pending, rather than closing the socket.
        let closed = stream.read(&mut chunk).await;
        let _ = closed_tx.send(closed);
    });
    let incoming = Request::builder()
        .method("GET")
        .uri("/cancel-before-headers")
        .header("traceparent", traceparent(id))
        .body(Body::empty())
        .unwrap();
    let root = RequestSpan.make_span(&incoming);
    let client = reqwest::Client::new();
    let mut pending = Box::pin(
        otel_http::send_client_request(
            client.get(&url),
            None,
            ClientRequestOptions {
                method: "GET",
                url: &url,
                route: Some("/cancel-before-headers"),
                request_phase: None,
            },
        )
        .instrument(root),
    );
    let headers = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        tokio::select! {
            headers = received_rx => headers.unwrap(),
            response = &mut pending => panic!("worker deliberately withheld response headers: {response:?}"),
        }
    })
    .await
    .expect("the HTTP send must start");
    drop(pending);
    let bytes = tokio::time::timeout(std::time::Duration::from_secs(5), closed_rx)
        .await
        .expect("dropping the caller must cancel the HTTP send")
        .unwrap()
        .unwrap();
    assert_eq!(bytes, 0, "the worker must observe TCP EOF");
    server.await.unwrap();
    let spans = assert_decisions(exporter, id, &[]);
    let root = spans
        .iter()
        .find(|span| span.span_kind == SpanKind::Server)
        .unwrap();
    let client = spans
        .iter()
        .find(|span| span.span_kind == SpanKind::Client)
        .unwrap();
    assert_eq!(client.parent_span_id, root.span_context.span_id());
    let propagated = headers
        .lines()
        .filter_map(|line| line.split_once(':'))
        .find(|(name, _)| name.eq_ignore_ascii_case("traceparent"))
        .unwrap()
        .1
        .trim();
    assert_eq!(
        propagated,
        format!(
            "00-{}-{}-01",
            client.span_context.trace_id(),
            client.span_context.span_id()
        )
    );
}

async fn assert_http_builder_error_is_preserved(exporter: &InMemorySpanExporter, id: u64) {
    let incoming = Request::builder()
        .uri("/invalid-upstream")
        .header("traceparent", traceparent(id))
        .body(Body::empty())
        .unwrap();
    let root = RequestSpan.make_span(&incoming);
    let error = otel_http::send_client_request(
        reqwest::Client::new().get("invalid-url"),
        None,
        ClientRequestOptions {
            method: "GET",
            url: "invalid-url",
            route: Some("/invalid-upstream"),
            request_phase: None,
        },
    )
    .instrument(root)
    .await
    .unwrap_err();
    assert!(error.is_builder());
    let spans = assert_decisions(exporter, id, &[]);
    let root = spans
        .iter()
        .find(|span| span.span_kind == SpanKind::Server)
        .unwrap();
    let client = spans
        .iter()
        .find(|span| span.span_kind == SpanKind::Client)
        .unwrap();
    assert_eq!(client.parent_span_id, root.span_context.span_id());
}

async fn assert_cached_grpc_channel_releases_request_span(exporter: &InMemorySpanExporter) {
    use futures_util::StreamExt;
    use std::time::Duration;
    use vllm_router_rs::backend::{pb::inference_server::InferenceServer, EngineFrontend};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker_url = format!("grpc://{}", listener.local_addr().unwrap());
    let connections = Arc::new(AtomicUsize::new(0));
    let accepted = connections.clone();
    let incoming =
        tokio_stream::wrappers::TcpListenerStream::new(listener).inspect(move |stream| {
            if stream.is_ok() {
                accepted.fetch_add(1, Ordering::SeqCst);
            }
        });
    let worker = MockVllmRs::default();
    let service = InferenceServer::new(worker.clone());
    let mut server = tokio::task::JoinSet::new();
    server.spawn(async move {
        tonic::transport::Server::builder()
            .add_service(service)
            .serve_with_incoming(incoming)
            .await
            .unwrap();
    });

    let model = fixture::model_fixture();
    // A fresh frontend has no startup probe or prewarmed backend channel.
    let frontend = EngineFrontend::with_request_timeout(Duration::from_secs(5));
    assert!(otel_trace::is_otel_enabled());
    for (index, phase) in ["cold", "cached"].into_iter().enumerate() {
        let prepared = frontend
            .prepare(fixture::chat_request(&model, "channel lifetime", false))
            .await
            .unwrap();
        async {
            // This reaches GrpcEngineBackend::channel_for, including its
            // Endpoint executor registration, rather than calling execute directly.
            let response = frontend.dispatch(&worker_url, prepared).await;
            assert_eq!(response.status(), StatusCode::OK);
            let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
                .await
                .unwrap();
            let reply: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(reply["choices"].as_array().unwrap().len(), 1);
        }
        .instrument(tracing::info_span!(
            target: "otel_trace",
            "grpc_channel_connect_request",
            phase
        ))
        .await;

        assert_eq!(worker.captured.lock().unwrap().len(), index + 1);
        assert_eq!(
            connections.load(Ordering::SeqCst),
            1,
            "the cached request must reuse the original TCP connection"
        );
        // Keep the frontend, cached channel and server alive while waiting.
        // Without channel_for's executor registration the connection retains
        // the cold request span, even though the RPC and response have finished.
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if exporter.get_finished_spans().unwrap().iter().any(|span| {
                    span.name == "grpc_channel_connect_request"
                        && attribute(span, "phase").as_str() == phase
                }) {
                    break;
                }
                SPAN_CLOSED.notified().await;
            }
        })
        .await
        .expect("a completed gRPC request span must close while its cached channel is alive");
    }
}

// The provider is process-global. Hold the lock through shutdown, including
// while unwinding a failed assertion, so each case sees only its own spans.
struct TraceSession {
    _subscriber: tracing::subscriber::DefaultGuard,
    _lock: tokio::sync::MutexGuard<'static, ()>,
}

impl Drop for TraceSession {
    fn drop(&mut self) {
        otel_trace::shutdown_otel();
    }
}

static SPAN_CLOSED: tokio::sync::Notify = tokio::sync::Notify::const_new();

struct NotifyClose;

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for NotifyClose {
    fn on_close(&self, _: tracing::span::Id, _: tracing_subscriber::layer::Context<'_, S>) {
        SPAN_CLOSED.notify_one();
    }
}

async fn trace_session() -> (TraceSession, InMemorySpanExporter) {
    static LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    let _lock = LOCK.lock().await;
    let exporter = InMemorySpanExporter::default();
    let provider = TracerProvider::builder()
        .with_simple_exporter(exporter.clone())
        .build();
    let prepared = PreparedOtel::from_parts(provider.clone(), provider.tracer("kv-decision-test"));
    let subscriber = tracing_subscriber::registry()
        .with(prepared.layer())
        .with(NotifyClose);
    let _subscriber = tracing::subscriber::set_default(subscriber);
    otel_trace::activate_otel(prepared);

    (TraceSession { _subscriber, _lock }, exporter)
}

#[tokio::test(flavor = "current_thread")]
async fn cached_grpc_channel_releases_request_span() {
    let (_session, exporter) = trace_session().await;
    assert_cached_grpc_channel_releases_request_span(&exporter).await;
}

#[tokio::test(flavor = "current_thread")]
async fn numeric_receipt_export_boundaries() {
    let (_session, exporter) = trace_session().await;
    assert_numeric_export_boundaries(&exporter);
}

#[tokio::test(flavor = "current_thread")]
async fn regular_and_transparent_http_dispatch() {
    let (_session, exporter) = trace_session().await;
    let regular = HttpWorker::spawn(false, false, false).await;
    let cfg = config(RoutingMode::Regular {
        worker_urls: vec![regular.url.clone()],
    });
    let context = common::create_test_context(cfg.clone());
    let router: Arc<dyn RouterTrait> =
        Arc::from(RouterFactory::create_router(&context).await.unwrap());
    let app = common::test_app::create_test_app(router.clone(), reqwest::Client::new(), &cfg);
    assert_eq!(
        route(app.clone(), payload("trace-model"), 1).await.status(),
        StatusCode::OK
    );
    regular.assert_first_generation_uses_a_cold_connection();
    let spans = assert_decisions(&exporter, 1, &["regular"]);
    assert_http_dispatch(&spans, &regular, "regular");
    assert_eq!(regular.calls.lock().unwrap().len(), 1);
    assert!(regular.calls.lock().unwrap()[0]
        .1
        .starts_with(&format!("00-{:032x}-", 1)));

    // Exercise the separate transparent selector and dispatch path under real middleware context.
    let mut incoming = Request::builder()
        .method("POST")
        .uri("/v1/completions")
        .header("traceparent", traceparent(2))
        .body(Body::empty())
        .unwrap();
    let root = RequestSpan.make_span(&incoming);
    let headers = std::mem::take(incoming.headers_mut());
    let response = router
        .route_transparent(
            Some(&headers),
            "/v1/completions",
            &Method::POST,
            payload("trace-model"),
        )
        .instrument(root)
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let spans = assert_decisions(&exporter, 2, &["regular"]);
    assert_http_dispatch(&spans, &regular, "regular");
}

#[tokio::test(flavor = "current_thread")]
async fn auth_and_pd_proxy_release_request_span() {
    use axum::routing::get;

    let (_session, exporter) = trace_session().await;
    let routes = Router::new()
        .route(
            "/validate",
            get(|headers: HeaderMap| async move {
                assert_eq!(headers[header::AUTHORIZATION], "Bearer test-key");
                assert!(!headers.contains_key("traceparent"));
                StatusCode::OK
            }),
        )
        .route("/v1/models", get(|| async { Json(json!({"data": []})) }));
    let prefill =
        HttpWorker::spawn_with_routes(true, false, false, HttpPreparation::Direct, routes).await;
    let decode = HttpWorker::spawn(false, false, false).await;
    let mut cfg = config(pd_mode(&prefill.url, &decode.url));
    // Skip KV discovery so the proxy and the validator both open cold connections.
    cfg.policy = PolicyConfig::RoundRobin;
    cfg.api_key_validation_urls = vec![format!("{}/validate", prefill.url)];
    let app = common::test_app::create_test_app_from_config(&cfg).await;
    let request = Request::builder()
        .uri("/v1/models")
        .header(header::AUTHORIZATION, "Bearer test-key")
        .header("traceparent", traceparent(303))
        .body(Body::empty())
        .unwrap();
    // Keep the app and its two client pools alive until after export.
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = axum::body::to_bytes(response.into_body(), 1024)
        .await
        .unwrap();
    assert_eq!(body.as_ref(), br#"{"data":[]}"#);
    assert_decisions(&exporter, 303, &[]);
}

#[tokio::test(flavor = "current_thread")]
async fn excluded_cache_reads_preserve_the_reason() {
    let (_session, exporter) = trace_session().await;
    let regular = HttpWorker::spawn(false, false, false).await;
    let cfg = config(RoutingMode::Regular {
        worker_urls: vec![regular.url.clone()],
    });
    let context = common::create_test_context(cfg.clone());
    let router: Arc<dyn RouterTrait> =
        Arc::from(RouterFactory::create_router(&context).await.unwrap());
    // A verified registration must keep the explicit cache-read exclusion,
    // rather than blame identity after its qualification becomes false.
    let provider = Arc::new(VerifiedEmpty(AtomicUsize::new(0)));
    let policies = std::iter::once(context.policy_registry.get_default_policy())
        .chain(context.policy_registry.get_policy("trace-model"));
    for policy in policies {
        policy
            .as_any()
            .downcast_ref::<vllm_router_rs::policies::KvAwarePolicy>()
            .unwrap()
            .register_target_with_cache_identity(
                &regular.url,
                vllm_router_rs::kv_index::RoutableTarget {
                    instance_id: "<TEST_ENGINE_VERIFIED_REGISTRATION>".into(),
                    dp_rank: 0,
                },
                vllm_router_rs::kv_index::CacheKey {
                    model: "trace-model".into(),
                    block_size: 1,
                },
                provider.clone(),
            );
    }
    for (case, extra, expected) in [
        (
            0,
            json!({"skip_reading_prefix_cache":true}),
            "skip_prefix_cache",
        ),
        (
            1,
            json!({"extra_body":{"skip_reading_prefix_cache":true}}),
            "skip_prefix_cache",
        ),
        (
            2,
            json!({"sampling_params":{"skip_reading_prefix_cache":true}}),
            "skip_prefix_cache",
        ),
        (
            3,
            json!({"skip_reading_external_kv":true}),
            "skip_external_kv",
        ),
        (
            4,
            json!({"skip_reading_prefix_cache":"invalid"}),
            "unsupported_cache_read",
        ),
        (
            5,
            json!({"prompt_logprobs":1}),
            "unsupported_prompt_scoring",
        ),
    ] {
        let mut body = payload("trace-model");
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let id = 100 + case * 2;
        let app = common::test_app::create_test_app(router.clone(), reqwest::Client::new(), &cfg);
        assert_eq!(
            route(app.clone(), body.clone(), id).await.status(),
            StatusCode::OK
        );
        let spans = assert_decisions(&exporter, id, &["regular"]);
        let receipt = spans.iter().find(|span| span.name == "kv_route").unwrap();
        assert_eq!(attribute(receipt, "outcome").to_string(), expected);
        assert_eq!(
            attribute(receipt, "credited_tokens").to_string(),
            "unavailable"
        );
        assert_http_dispatch(&spans, &regular, "regular");

        let incoming = Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header("traceparent", traceparent(id + 1))
            .body(Body::empty())
            .unwrap();
        let root = RequestSpan.make_span(&incoming);
        let response = router
            .route_transparent(
                Some(incoming.headers()),
                "/v1/completions",
                &Method::POST,
                body,
            )
            .instrument(root)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let spans = assert_decisions(&exporter, id + 1, &["regular"]);
        let receipt = spans.iter().find(|span| span.name == "kv_route").unwrap();
        assert_eq!(attribute(receipt, "outcome").to_string(), expected);
        assert_http_dispatch(&spans, &regular, "regular");
    }
    assert_eq!(
        provider.0.load(Ordering::Relaxed),
        0,
        "excluded reads must not query placement"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn http_render_and_tokenize_fallback() {
    let (_session, exporter) = trace_session().await;
    for (preparation, id) in [
        (HttpPreparation::Render, 200),
        (HttpPreparation::TokenizeFallback, 210),
    ] {
        let worker = HttpWorker::spawn_with_preparation(false, false, false, preparation).await;
        let cfg = config(RoutingMode::Regular {
            worker_urls: vec![worker.url.clone()],
        });
        let context = common::create_test_context(cfg.clone());
        let router = Arc::from(RouterFactory::create_router(&context).await.unwrap());
        let app = common::test_app::create_test_app(router, reqwest::Client::new(), &cfg);
        let mut body = payload("trace-model");
        body["prompt"] = json!("cold text");
        assert_eq!(route(app.clone(), body, id).await.status(), StatusCode::OK);
        worker.assert_preparation_uses_a_cold_kept_connection(
            preparation == HttpPreparation::TokenizeFallback,
        );
        let spans = assert_decisions(&exporter, id, &["regular"]);
        assert_http_dispatch(&spans, &worker, "regular");
        assert_eq!(worker.calls.lock().unwrap().len(), 1);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn cancellation_before_response_headers() {
    let (_session, exporter) = trace_session().await;
    assert_http_cancellation_before_headers(&exporter, 300).await;
}

#[tokio::test(flavor = "current_thread")]
async fn builder_error_preserves_context() {
    let (_session, exporter) = trace_session().await;
    assert_http_builder_error_is_preserved(&exporter, 302).await;
}

#[tokio::test(flavor = "current_thread")]
async fn http_pd_dispatch() {
    let (_session, exporter) = trace_session().await;
    for (push, first_id) in [(false, 10), (true, 20)] {
        let prefill = HttpWorker::spawn(true, push, false).await;
        let decode = HttpWorker::spawn(false, false, false).await;
        let cfg = config(pd_mode(&prefill.url, &decode.url));
        let context = common::create_test_context(cfg.clone());
        let router = Arc::from(RouterFactory::create_router(&context).await.unwrap());
        let app = common::test_app::create_test_app(router, reqwest::Client::new(), &cfg);
        // First request makes a deferred Decode commitment; push mode's second uses concurrent legs.
        for id in first_id..first_id + 2 {
            assert_eq!(
                route(app.clone(), payload("trace-model"), id)
                    .await
                    .status(),
                StatusCode::OK
            );
            let spans = assert_decisions(&exporter, id, &["prefill", "decode"]);
            assert_http_dispatch(&spans, &prefill, "prefill");
            assert_http_dispatch(&spans, &decode, "decode");
        }
        assert_eq!(prefill.calls.lock().unwrap().len(), 2);
        assert_eq!(decode.calls.lock().unwrap().len(), 2);
    }
}

async fn route_bypass(
    publisher: &kv_fixture::KvPublisher,
    prefill: &str,
    decode: &str,
    exporter: &InMemorySpanExporter,
    id: u64,
    kv_prefill: bool,
) -> Vec<SpanData> {
    use vllm_router_rs::server::{PdPrefillBypassConfig, PdPrefillBypassPolicy};

    let mut mode = pd_mode(prefill, decode);
    if let RoutingMode::VllmPrefillDecode { prefill_policy, .. } = &mut mode {
        *prefill_policy = (!kv_prefill).then_some(PolicyConfig::RoundRobin);
    }
    let cfg = config(mode);
    let context = common::create_test_context(cfg.clone());
    let router = RouterFactory::create_router(&context).await.unwrap();
    PdPrefillBypassConfig {
        policy: Some(PdPrefillBypassPolicy::ShortSuffix),
        ..Default::default()
    }
    .prepare(&cfg)
    .unwrap()
    .unwrap()
    .install(router.as_ref())
    .unwrap();
    let prompt: Vec<u32> = (0..33).collect();
    if decode.starts_with("grpc://") {
        use vllm_router_rs::routers::http::vllm_pd_router::VllmPDRouter;

        router
            .as_any()
            .downcast_ref::<VllmPDRouter>()
            .unwrap()
            .pin_test_token_ids(prompt.clone());
    }
    publisher.restore(&prompt[..32], 16).await;
    let app = common::test_app::create_test_app(Arc::from(router), reqwest::Client::new(), &cfg);
    let mut body = payload("trace-model");
    body["prompt"] = json!(prompt);
    assert_eq!(route(app, body, id).await.status(), StatusCode::OK);
    let stages: &[&str] = if kv_prefill {
        &["prefill", "decode"]
    } else {
        &["decode"]
    };
    let spans = assert_decisions_and_dispatches(exporter, id, stages, &["decode"]);
    assert!(!spans.iter().any(|s| s.name == "prefill_dispatch"));
    assert_eq!(
        spans.iter().filter(|s| s.name == "decode_dispatch").count(),
        1
    );
    spans
}

fn bypass_layout(publisher: &kv_fixture::KvPublisher) -> Value {
    let mut layout = json!(publisher.layout("trace-model", 16));
    layout["nixl_pull_local_prefill"] = json!(true);
    layout
}

#[tokio::test(flavor = "current_thread")]
async fn http_bypass_dispatch_belongs_to_decode() {
    let (_session, exporter) = trace_session().await;
    assert_http_bypass(&exporter, 61, false).await;
}

#[tokio::test(flavor = "current_thread")]
async fn http_bypass_keeps_kv_prefill_decision_without_dispatch() {
    let (_session, exporter) = trace_session().await;
    assert_http_bypass(&exporter, 64, true).await;
}

async fn assert_http_bypass(exporter: &InMemorySpanExporter, id: u64, kv_prefill: bool) {
    use axum::routing::get;

    let publisher = kv_fixture::KvPublisher::bind();
    let sources = json!({"0": {
        "publisher":"zmq", "endpoint":publisher.endpoint, "replay_endpoint":publisher.replay_endpoint,
        "topic":kv_fixture::TOPIC, "enable_kv_cache_events":true,
    }});
    let info = json!({"vllm_config":{
        "model_config":{"model":"trace-model"}, "cache_config":{"block_size":16}
    }});
    let routes = Router::new()
        .route("/server_info", get(Json(info)))
        .route("/kv_event_sources", get(Json(sources)))
        .route(
            "/kv_routing_capabilities",
            get(Json(bypass_layout(&publisher))),
        );
    let p = HttpWorker::spawn(true, false, false).await;
    let d =
        HttpWorker::spawn_with_routes(false, false, false, HttpPreparation::Direct, routes).await;
    let spans = route_bypass(&publisher, &p.url, &d.url, exporter, id, kv_prefill).await;
    assert!(p.calls.lock().unwrap().is_empty());
    assert_http_dispatch(&spans, &d, "decode");
    let calls = d.calls.lock().unwrap();
    assert_eq!(calls.len(), 1);
    assert!(calls[0].0["kv_transfer_params"]["max_local_prefill_tokens"].is_u64());
}

#[tokio::test(flavor = "current_thread")]
async fn grpc_bypass_dispatch_belongs_to_decode() {
    use vllm_router_rs::backend::{control::KvEventSourcesResponse, pb};

    let (_session, exporter) = trace_session().await;
    let publisher = kv_fixture::KvPublisher::bind();
    let sources = KvEventSourcesResponse {
        sources: vec![pb::KvEventSource {
            transport: "zmq".into(),
            endpoint: publisher.endpoint.clone(),
            replay_endpoint: publisher.replay_endpoint.clone(),
            topic: kv_fixture::TOPIC.into(),
            data_parallel_rank: Some(0),
            ..Default::default()
        }],
        kv_routing_capabilities: Some(serde_json::to_vec(&bypass_layout(&publisher)).unwrap()),
    };
    let p = MockVllmRsServer::spawn().await;
    let d = MockVllmRsServer::spawn_with_kv_event_sources(16, "trace-model", sources).await;
    route_bypass(&publisher, &p.grpc_url, &d.grpc_url, &exporter, 62, false).await;
    assert!(p.captured().is_empty());
    let calls = d.captured();
    assert_eq!(calls.len(), 1);
    assert!(calls[0].kv_transfer_params.as_ref().unwrap()["max_local_prefill_tokens"].is_u64());
}

#[tokio::test(flavor = "current_thread")]
async fn regular_grpc_dispatch() {
    let (_session, exporter) = trace_session().await;
    let model = fixture::model_fixture();
    let model_name = model.path().to_str().unwrap();
    let grpc = MockVllmRsServer::spawn().await;
    let cfg = config(RoutingMode::Regular {
        worker_urls: vec![grpc.grpc_url.clone()],
    });
    let context = common::create_test_context(cfg.clone());
    let router = Arc::from(RouterFactory::create_router(&context).await.unwrap());
    let app = common::test_app::create_test_app(router, reqwest::Client::new(), &cfg);
    assert_eq!(
        route(app.clone(), payload(model_name), 30).await.status(),
        StatusCode::OK
    );
    assert_decisions(&exporter, 30, &["regular"]);
    assert_eq!(grpc.captured().len(), 1);
    assert_eq!(grpc.captured()[0].token_ids, [1, 2, 3, 4]);
    assert_eq!(
        route(app.clone(), payload(model_name), 31).await.status(),
        StatusCode::OK
    );
    assert_decisions(&exporter, 31, &["regular"]);
    assert_eq!(grpc.captured().len(), 2);
    assert_eq!(grpc.captured()[1].token_ids, [1, 2, 3, 4]);
}

#[tokio::test(flavor = "current_thread")]
async fn grpc_pd_dispatch() {
    let (_session, exporter) = trace_session().await;
    let model = fixture::model_fixture();
    let model_name = model.path().to_str().unwrap();
    for (push, first_id) in [(false, 40), (true, 50)] {
        let mut kvt = json!({"remote_engine_id":"P","remote_block_ids":[[1]],
            "do_remote_prefill":true,"do_remote_decode":false});
        if push {
            kvt["remote_host"] = json!("127.0.0.1");
            kvt["remote_port"] = json!(9100);
            kvt["transfer_mode"] = json!("push");
        }
        let p = MockVllmRsServer::spawn_with_state(MockVllmRs {
            finish_kv_transfer_params: Some(kvt),
            ..Default::default()
        })
        .await;
        let d = MockVllmRsServer::spawn().await;
        let cfg = config(pd_mode(&p.grpc_url, &d.grpc_url));
        let context = common::create_test_context(cfg.clone());
        let router = Arc::from(RouterFactory::create_router(&context).await.unwrap());
        let app = common::test_app::create_test_app(router, reqwest::Client::new(), &cfg);
        for id in first_id..first_id + 2 {
            assert_eq!(
                route(app.clone(), payload(model_name), id).await.status(),
                StatusCode::OK
            );
            assert_decisions(&exporter, id, &["prefill", "decode"]);
        }
        assert_eq!((p.captured().len(), d.captured().len()), (2, 2));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn profiling_connections_release_the_request_span() {
    let (_session, exporter) = trace_session().await;
    // A failed Prefill awaits the stop. Keep the start connection pooled
    // in one case and force the stop to open a fresh one in the other.
    for (id, connection) in [(61, "keep-alive"), (62, "close")] {
        let routes = Router::new().route(
            "/v1/completions",
            axum::routing::post(move || async move {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    [(header::CONNECTION, connection)],
                )
            }),
        );
        let p =
            HttpWorker::spawn_with_routes(true, false, true, HttpPreparation::Direct, routes).await;
        let d = HttpWorker::spawn(false, false, false).await;
        let mut cfg = config(pd_mode(&p.url, &d.url));
        cfg.enable_profiling = true;
        let context = common::create_test_context(cfg.clone());
        let router = Arc::from(RouterFactory::create_router(&context).await.unwrap());
        let app = common::test_app::create_test_app(router, reqwest::Client::new(), &cfg);
        assert_eq!(
            route(app.clone(), payload("trace-model"), id)
                .await
                .status(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
        let connections = p.connections.lock().unwrap();
        let peer = |path: &str| connections.iter().find(|(p, _)| p == path).unwrap().1;
        assert_eq!(
            peer("/start_profile") == peer("/stop_profile"),
            connection == "keep-alive"
        );
        assert_decisions(&exporter, id, &["prefill"]);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn rejected_decode_admission_exports_no_prefill_decision() {
    use vllm_router_rs::core::Worker;
    use vllm_router_rs::policies::{LoadBalancingPolicy, RequestHeaders};

    #[derive(Debug, Default)]
    struct RejectDecode(AtomicUsize);
    impl LoadBalancingPolicy for RejectDecode {
        fn select_worker_with_headers(
            &self,
            _: &[Arc<dyn Worker>],
            _: Option<&str>,
            _: Option<&RequestHeaders>,
        ) -> Option<usize> {
            self.0.fetch_add(1, Ordering::Relaxed);
            None
        }

        fn name(&self) -> &'static str {
            "reject-decode"
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    let (_session, exporter) = trace_session().await;
    let p = HttpWorker::spawn(true, false, false).await;
    let d = HttpWorker::spawn(false, false, false).await;
    let cfg = config(pd_mode(&p.url, &d.url));
    let context = common::create_test_context(cfg.clone());
    let router = Arc::from(RouterFactory::create_router(&context).await.unwrap());
    let reject = Arc::new(RejectDecode::default());
    context.policy_registry.set_decode_policy(reject.clone());
    let app = common::test_app::create_test_app(router, reqwest::Client::new(), &cfg);
    assert_eq!(
        route(app, payload("trace-model"), 63).await.status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(reject.0.load(Ordering::Relaxed), 1);
    assert!(p.calls.lock().unwrap().is_empty());
    assert!(d.calls.lock().unwrap().is_empty());
    assert_decisions(&exporter, 63, &[]);
}

#[tokio::test(flavor = "current_thread")]
async fn failed_prefill_skips_decode() {
    let (_session, exporter) = trace_session().await;
    // A failed Prefill never dispatches Decode and therefore has no Decode decision.
    let p = HttpWorker::spawn(true, false, true).await;
    let d = HttpWorker::spawn(false, false, false).await;
    let cfg = config(pd_mode(&p.url, &d.url));
    let context = common::create_test_context(cfg.clone());
    let router = Arc::from(RouterFactory::create_router(&context).await.unwrap());
    let app = common::test_app::create_test_app(router, reqwest::Client::new(), &cfg);
    assert!(route(app.clone(), payload("trace-model"), 60)
        .await
        .status()
        .is_server_error());
    assert_decisions(&exporter, 60, &["prefill"]);
    assert!(d.calls.lock().unwrap().is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn disabled_tracing_forwards_passive_context() {
    let (_session, exporter) = trace_session().await;
    let regular = HttpWorker::spawn(false, false, false).await;
    otel_trace::shutdown_otel();

    let before = exporter.get_finished_spans().unwrap().len();
    let cfg = config(RoutingMode::Regular {
        worker_urls: vec![regular.url.clone()],
    });
    let context = common::create_test_context(cfg.clone());
    let router = Arc::from(RouterFactory::create_router(&context).await.unwrap());
    let app = common::test_app::create_test_app(router, reqwest::Client::new(), &cfg);
    assert_eq!(
        route(app.clone(), payload("trace-model"), 70)
            .await
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        exporter.get_finished_spans().unwrap().len(),
        before,
        "disabled KV routing must create no observation spans"
    );
    assert_eq!(
        regular.calls.lock().unwrap().last().unwrap().1,
        traceparent(70),
        "disabled observation preserves passive context forwarding"
    );
}
