use super::*;
use crate::core::BasicWorker;
use axum::body::{to_bytes, Body};
use http::{header, Method};
use serde_json::Value;
use tower::ServiceExt;

async fn state(enable_igw: bool, validation_urls: Vec<String>) -> Arc<AppState> {
    let config = RouterConfig {
        enable_igw,
        worker_startup_timeout_secs: 5,
        ..Default::default()
    };
    let client = Client::builder().no_proxy().build().unwrap();
    let context = Arc::new(AppContext::new(config, client, 16, None, validation_urls).unwrap());
    let regular = RouterFactory::create_regular_router(&[], &context)
        .await
        .unwrap();
    let (router, router_manager): (Arc<dyn RouterTrait>, _) = if enable_igw {
        let manager = Arc::new(RouterManager::new(
            context.router_config.clone(),
            context.client.clone(),
            context.worker_registry.clone(),
            context.policy_registry.clone(),
        ));
        manager.register_router(RouterId::new("http-regular".into()), Arc::from(regular));
        (manager.clone(), Some(manager))
    } else {
        (Arc::from(regular), None)
    };
    Arc::new(AppState {
        context,
        router,
        router_manager,
        concurrency_queue_tx: None,
    })
}

async fn json_response(app: &Router, request: Request, expected: StatusCode) -> Value {
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), expected);
    assert_eq!(response.headers()[header::CONTENT_TYPE], "application/json");
    let body = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
    serde_json::from_slice(&body).unwrap()
}

fn register_worker(config: Value) -> Request {
    Request::post("/workers")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(config.to_string()))
        .unwrap()
}

fn list() -> Request {
    Request::get("/workers").body(Body::empty()).unwrap()
}

const URL: &str = "http://worker:8000";
const WORKER_PATH: &str = "/workers/http%3A%2F%2Fworker%3A8000";

fn lookup() -> Request {
    Request::get(WORKER_PATH).body(Body::empty()).unwrap()
}

fn remove() -> Request {
    Request::delete(WORKER_PATH).body(Body::empty()).unwrap()
}

#[tokio::test]
async fn single_router_lists_each_role_and_deletes_only_the_selected_url() {
    let state = state(false, vec![]).await;
    let registry = &state.context.worker_registry;
    registry.register(Arc::new(BasicWorker::new(URL.into(), WorkerType::Regular)));
    registry.register(Arc::new(BasicWorker::new(
        "http://prefill:8000".into(),
        WorkerType::Prefill {
            bootstrap_port: Some(9010),
        },
    )));
    registry.register(Arc::new(BasicWorker::new(
        "http://decode:8000".into(),
        WorkerType::Decode,
    )));
    let app = build_app(state.clone(), 4096, vec![], vec![], false);

    let listed = json_response(&app, list(), StatusCode::OK).await;
    assert_eq!(listed["total"], 3);
    assert_eq!(
        listed["stats"],
        json!({"regular_count": 1, "prefill_count": 1, "decode_count": 1})
    );
    let workers = listed["workers"].as_array().unwrap();
    assert_eq!(workers.len(), 3);
    for role in ["regular", "prefill", "decode"] {
        let worker = workers.iter().find(|w| w["worker_type"] == role).unwrap();
        if role == "prefill" {
            assert_eq!(worker["bootstrap_port"], 9010);
        } else {
            assert!(worker.get("bootstrap_port").is_none());
        }
    }

    assert_eq!(
        json_response(&app, lookup(), StatusCode::OK).await["url"],
        URL
    );
    assert_eq!(
        json_response(&app, remove(), StatusCode::OK).await["success"],
        true
    );
    let missing = json_response(&app, lookup(), StatusCode::NOT_FOUND).await;
    assert_eq!(missing["code"], "WORKER_NOT_FOUND");
    assert!(registry.get_by_url(URL).is_none());
    assert_eq!(registry.get_prefill_workers().len(), 1);
    assert_eq!(registry.get_decode_workers().len(), 1);
}

#[tokio::test]
async fn igw_worker_registration_retains_model_routing_metadata_until_removal() {
    let app = build_app(state(true, vec![]).await, 4096, vec![], vec![], false);
    let request = register_worker(json!({
        "url": URL, "model_id": "my-model", "priority": 80, "cost": 0.5,
        "labels": {"region": "east"}
    }));
    let created = json_response(&app, request, StatusCode::OK).await;
    assert_eq!(created["success"], true);
    let listed = json_response(&app, list(), StatusCode::OK).await;
    assert_eq!(listed["total"], 1);
    assert_eq!(listed["stats"]["by_type"]["regular"], 1);
    assert_eq!(listed["workers"][0], created["worker"]);
    let worker = json_response(&app, lookup(), StatusCode::OK).await;
    assert_eq!(worker["url"], URL);
    assert_eq!(worker["model_id"], "my-model");
    assert_eq!(worker["priority"], 80);
    assert_eq!(worker["cost"], 0.5);
    assert_eq!(worker["metadata"]["region"], "east");

    let deleted = json_response(&app, remove(), StatusCode::OK).await;
    assert_eq!(deleted["success"], true);
    assert_eq!(
        json_response(&app, list(), StatusCode::OK).await["total"],
        0
    );
    let missing = json_response(&app, lookup(), StatusCode::NOT_FOUND).await;
    assert_eq!(missing["code"], "WORKER_NOT_FOUND");
    let repeat = json_response(&app, remove(), StatusCode::BAD_REQUEST).await;
    assert_eq!(repeat["code"], "WORKER_NOT_FOUND");
}

#[tokio::test]
async fn rejected_rank_suffix_does_not_register_a_worker_in_either_mode() {
    for (igw, code) in [(false, "ADD_WORKER_FAILED"), (true, "INVALID_WORKER_URL")] {
        let app = build_app(state(igw, vec![]).await, 4096, vec![], vec![], false);
        let request = register_worker(json!({"url": "http://worker:8000@0", "model_id": "model"}));
        let error = json_response(&app, request, StatusCode::BAD_REQUEST).await;
        assert_eq!(error["code"], code);
        assert!(error["error"].as_str().unwrap().contains("without @rank"));
        assert_eq!(
            json_response(&app, list(), StatusCode::OK).await["total"],
            0
        );
    }
}

#[tokio::test]
async fn configured_validation_rejects_unauthorized_requests_before_dispatch() {
    let state = state(false, vec!["http://unused.invalid".into()]).await;
    state
        .context
        .worker_registry
        .register(Arc::new(BasicWorker::new(URL.into(), WorkerType::Regular)));
    let app = build_app(state.clone(), 4096, vec![], vec![], true);
    for path in [
        "/liveness",
        "/readiness",
        "/health",
        "/health_generate",
        "/v1/models",
        "/get_model_info",
        "/get_server_info",
        "/list_workers",
        "/get_loads",
        "/scheduling/diagnostics",
        "/workers",
        WORKER_PATH,
        "/v1/responses/id",
        "/v1/responses/id/input",
        "/custom-endpoint",
    ] {
        let request = Request::get(path).body(Body::empty()).unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED, "{path}");
    }
    for (path, body) in [
        ("/flush_cache", json!({})),
        ("/add_worker?url=http://new", json!({})),
        ("/remove_worker?url=http://worker:8000", json!({})),
        ("/finish_session?session_id=test", json!({})),
        ("/workers", json!({"url":"http://new"})),
        ("/generate", json!({"text":"hi"})),
        ("/inference/v1/generate", json!({"token_ids":[1]})),
        (
            "/v1/chat/completions",
            json!({"messages":[{"role":"user","content":"hi"}]}),
        ),
        ("/v1/completions", json!({"prompt":"hi"})),
        ("/v1/embeddings", json!({"input":"hi"})),
        ("/rerank", json!({"query":"q","documents":["a"]})),
        ("/v1/rerank", json!({"query":"q","documents":["a"]})),
        ("/v1/responses", json!({"input":"hi"})),
        ("/v1/responses/id/cancel", json!({})),
    ] {
        let request = Request::post(path)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED, "{path}");
    }
    for path in [WORKER_PATH, "/v1/responses/id"] {
        let request = Request::delete(path).body(Body::empty()).unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED, "{path}");
    }
    let request = Request::post("/v1/messages").body(Body::empty()).unwrap();
    let error = json_response(&app, request, StatusCode::UNAUTHORIZED).await;
    assert_eq!(error["error"]["type"], "authentication_error");
    assert_eq!(error["error"]["message"], AUTH_FAILURE_MESSAGE);
    assert_eq!(state.router.get_worker_urls(), [URL]);
    assert!(state.context.api_key_cache.read().await.is_empty());
}

#[tokio::test]
async fn validation_falls_through_and_caches_both_outcomes() {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let validator = Router::new().route(
        "/{name}",
        get(
            move |Path(name): Path<String>, headers: http::HeaderMap| async move {
                let valid = name == "second" && headers[header::AUTHORIZATION] == "Bearer valid";
                tx.send(name).unwrap();
                if valid {
                    StatusCode::OK
                } else {
                    StatusCode::UNAUTHORIZED
                }
            },
        ),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, validator).await.unwrap() });
    let urls = ["first", "second", "third"].map(|name| format!("{url}/{name}"));
    let app = build_app(state(false, urls.into()).await, 4096, vec![], vec![], false);
    for (key, status) in [
        ("valid", StatusCode::OK),
        ("invalid", StatusCode::UNAUTHORIZED),
    ] {
        for _ in 0..2 {
            let request = Request::get("/liveness")
                .header(header::AUTHORIZATION, format!("Bearer  {key}"))
                .body(Body::empty())
                .unwrap();
            assert_eq!(app.clone().oneshot(request).await.unwrap().status(), status);
        }
    }
    server.abort();
    let mut calls = Vec::new();
    while let Ok(name) = rx.try_recv() {
        calls.push(name);
    }
    assert_eq!(calls, ["first", "second", "first", "second", "third"]);
}

#[tokio::test]
async fn cors_allows_only_configured_origins_and_exposes_the_request_id() {
    let origin = "https://client.example";
    let app = build_app(
        state(false, vec![]).await,
        4096,
        vec![],
        vec![origin.into()],
        false,
    );
    for caller in [origin, "https://other.example"] {
        let request = Request::builder()
            .method(Method::OPTIONS)
            .uri("/v1/completions")
            .header(header::ORIGIN, caller)
            .header(header::ACCESS_CONTROL_REQUEST_METHOD, "POST")
            .body(Body::empty())
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        if caller == origin {
            assert_eq!(
                response.headers()[header::ACCESS_CONTROL_ALLOW_ORIGIN],
                origin
            );
            assert_eq!(response.headers()[header::ACCESS_CONTROL_MAX_AGE], "3600");
        } else {
            assert!(!response
                .headers()
                .contains_key(header::ACCESS_CONTROL_ALLOW_ORIGIN));
        }
    }
    let request = Request::get("/liveness")
        .header(header::ORIGIN, origin)
        .body(Body::empty())
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    assert_eq!(
        response.headers()[header::ACCESS_CONTROL_EXPOSE_HEADERS],
        "x-request-id"
    );
    assert!(response.headers().contains_key("x-request-id"));
}
