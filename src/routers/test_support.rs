use axum::{
    extract::Request,
    http::{header::AUTHORIZATION, StatusCode},
    middleware::{self, Next},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use tokio::{net::TcpListener, sync::watch, task::JoinHandle};

type RequestLog = watch::Receiver<Vec<(String, StatusCode)>>;

/// Records only the path and response status for each worker request.
pub(super) async fn start_admin_auth_mock_server(
    api_key: Option<&str>,
) -> (String, JoinHandle<()>, RequestLog) {
    start_worker_auth_mock_server(api_key, api_key).await
}

/// P/D health and administrative probes can have different credential scopes.
pub(super) async fn start_pd_admin_auth_mock_server(
    api_key: Option<&str>,
    health_api_key: Option<&str>,
) -> (String, JoinHandle<()>, RequestLog) {
    start_worker_auth_mock_server(api_key, health_api_key).await
}

async fn start_worker_auth_mock_server(
    api_key: Option<&str>,
    health_api_key: Option<&str>,
) -> (String, JoinHandle<()>, RequestLog) {
    let expected = api_key.map(|key| format!("Bearer {key}"));
    let health_expected = health_api_key.map(|key| format!("Bearer {key}"));
    let (recorded, requests) = watch::channel(Vec::new());
    let authorize = move |req: Request, next: Next| {
        let expected = if req.uri().path() == "/health" {
            &health_expected
        } else {
            &expected
        };
        let authorized = req
            .headers()
            .get_all(AUTHORIZATION)
            .iter()
            .map(|value| value.as_bytes())
            .eq(expected.as_deref().map(str::as_bytes));
        let path = req.uri().path().to_owned();
        let recorded = recorded.clone();
        async move {
            let response = if authorized {
                next.run(req).await
            } else {
                StatusCode::UNAUTHORIZED.into_response()
            };
            recorded.send_modify(|log| log.push((path, response.status())));
            response
        }
    };
    let ok = || async { StatusCode::OK };
    let app = Router::new()
        .route("/health", get(ok))
        .route(
            "/v1/models",
            get(Json(serde_json::json!({"data":[{"id":"test"}]}))),
        )
        .route("/kv_event_sources", get(Json(serde_json::json!({}))))
        .route("/flush_cache", post(ok))
        .route(
            "/load",
            get(|| async { Json(serde_json::json!({"server_load": 7})) }),
        )
        .route_layer(middleware::from_fn(authorize));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (format!("http://{addr}"), handle, requests)
}
