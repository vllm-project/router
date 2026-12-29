use super::*;
use crate::{routers::RouterFactory, server::AppContext};
use axum::{body::Body, middleware::from_fn_with_state, Extension, Router};
use futures::FutureExt;
use tower::ServiceExt;

async fn echoed_request_id(request: Request) -> String {
    let app = Router::new()
        .fallback(
            |Extension(RequestId(id)): Extension<RequestId>| async move {
                (StatusCode::BAD_GATEWAY, [("x-request-id", "upstream")], id)
            },
        )
        .layer(RequestIdLayer::new(vec![
            "x-correlation-id".into(),
            "x-request-id".into(),
        ]));
    let response = app.oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    let id = response.headers()["x-request-id"]
        .to_str()
        .unwrap()
        .to_owned();
    let body = axum::body::to_bytes(response.into_body(), 1024)
        .await
        .unwrap();
    assert_eq!(body.as_ref(), id.as_bytes());
    id
}

#[tokio::test]
async fn request_id_uses_the_first_text_header_even_on_error_responses() {
    for (primary, expected) in [
        (HeaderValue::from_static("preferred"), "preferred"),
        (HeaderValue::from_bytes(b"\xff").unwrap(), "fallback"),
    ] {
        let request = Request::post("/v1/chat/completions")
            .header("x-request-id", "fallback")
            .header("x-correlation-id", primary)
            .body(Body::empty())
            .unwrap();
        assert_eq!(echoed_request_id(request).await, expected);
    }
}

#[tokio::test]
async fn generated_request_id_matches_the_endpoint_and_ignores_the_query() {
    for (path, prefix) in [
        ("/v1/chat/completions", "chatcmpl-"),
        ("/v1/completions", "cmpl-"),
        ("/inference/v1/generate", "gnt-"),
        ("/v1/embeddings?next=/generate", "req-"),
    ] {
        let request = Request::post(path).body(Body::empty()).unwrap();
        let id = echoed_request_id(request).await;
        let suffix = id
            .strip_prefix(prefix)
            .unwrap_or_else(|| panic!("{path}: {id}"));
        assert_eq!(suffix.len(), 24);
        assert!(suffix.bytes().all(|byte| byte.is_ascii_alphanumeric()));
    }
}

async fn limited_app(
    capacity: usize,
    queue_size: usize,
) -> (Router, Arc<TokenBucket>, Option<QueueProcessor>) {
    let context = Arc::new(
        AppContext::new(
            Default::default(),
            reqwest::Client::new(),
            capacity,
            None,
            vec![],
        )
        .unwrap(),
    );
    let bucket = context.rate_limiter.clone();
    let (limiter, processor) =
        ConcurrencyLimiter::new(bucket.clone(), queue_size, Duration::from_secs(5));
    let state = Arc::new(AppState {
        router: Arc::from(RouterFactory::create_router(&context).await.unwrap()),
        context,
        concurrency_queue_tx: limiter.queue_tx,
        router_manager: None,
    });
    let app = Router::new()
        .fallback(|| async { StatusCode::BAD_GATEWAY })
        .layer(from_fn_with_state(state, concurrency_limit_middleware));
    (app, bucket, processor)
}

#[tokio::test]
async fn immediate_admission_returns_the_token_even_when_the_handler_fails() {
    let (app, bucket, _) = limited_app(1, 0).await;
    let request = Request::post("/v1/completions")
        .body(Body::empty())
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert!(bucket.try_acquire(1.0).await.is_ok());
}

#[tokio::test]
async fn disabled_or_full_queue_rejects_with_retry_after() {
    let request = || {
        Request::post("/v1/completions")
            .body(Body::empty())
            .unwrap()
    };
    // Zero capacity keeps the bucket empty regardless of wall-clock refills.
    let (disabled, _, _) = limited_app(0, 0).await;
    let (enabled, _, _processor) = limited_app(0, 1).await;
    let mut waiting = Box::pin(enabled.clone().oneshot(request()));
    assert!(futures::poll!(&mut waiting).is_pending());

    for app in [disabled, enabled] {
        let response = app
            .oneshot(request())
            .now_or_never()
            .expect("overload must reject without waiting for a permit")
            .unwrap();
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(response.headers()[header::RETRY_AFTER], "1");
    }
}

#[tokio::test]
async fn embeddings_queue_gauge_balances_on_permit_timeout_and_channel_close() {
    let (app, _, processor) = limited_app(0, 1).await;
    let mut processor = processor.unwrap();
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);

    for (permit, expected) in [
        (Some(Ok(())), StatusCode::BAD_GATEWAY),
        (
            Some(Err(StatusCode::REQUEST_TIMEOUT)),
            StatusCode::REQUEST_TIMEOUT,
        ),
        (None, StatusCode::INTERNAL_SERVER_ERROR),
    ] {
        let request = Request::post("/v1/embeddings").body(Body::empty()).unwrap();
        let mut response = Box::pin(app.clone().oneshot(request));
        assert!(futures::poll!(&mut response).is_pending());
        assert!(handle
            .render()
            .contains("vllm_router_embeddings_queue_size 1\n"));

        // Drive the permit channel directly instead of racing a background worker.
        let queued = processor.queue_rx.try_recv().unwrap();
        match permit {
            Some(result) => queued.permit_tx.send(result).unwrap(),
            None => drop(queued.permit_tx),
        }
        let response = response.now_or_never().expect("permit resolved").unwrap();
        assert_eq!(response.status(), expected);
        assert!(handle
            .render()
            .contains("vllm_router_embeddings_queue_size 0\n"));
    }
}

async fn queue_results(queue_timeout: Duration, age: Duration) -> [Result<(), StatusCode>; 2] {
    let now = Instant::now();
    queue_results_with_timestamp(queue_timeout, age, now, now.checked_sub(age)).await
}

async fn queue_results_with_timestamp(
    queue_timeout: Duration,
    age: Duration,
    now: Instant,
    backdated: Option<Instant>,
) -> [Result<(), StatusCode>; 2] {
    let queued_at = match backdated {
        Some(queued_at) => queued_at,
        None => {
            // Preserve the requested age even if the clock cannot be backdated.
            // Falling back to `now` without waiting would change the test case.
            tokio::time::sleep(age).await;
            now
        }
    };
    // Start token replenishment only after any fallback aging delay.
    let bucket = Arc::new(TokenBucket::new(1, 1));
    bucket.try_acquire(1.0).await.unwrap();
    let (tx, rx) = mpsc::channel(2);
    let (first_tx, first_rx) = oneshot::channel();
    let (second_tx, second_rx) = oneshot::channel();
    for permit_tx in [first_tx, second_tx] {
        tx.send(QueuedRequest {
            queued_at,
            permit_tx,
        })
        .await
        .unwrap();
    }
    drop(tx);
    let processor = QueueProcessor::new(bucket, rx, queue_timeout);
    tokio::time::timeout(Duration::from_secs(6), async {
        let ((), first, second) = tokio::join!(processor.run(), first_rx, second_rx);
        [first.unwrap(), second.unwrap()]
    })
    .await
    .expect("queue permits must resolve within the test deadline")
}

#[tokio::test]
async fn unrepresentable_backdate_preserves_age_without_refilling_bucket() {
    assert_eq!(
        queue_results_with_timestamp(
            Duration::from_secs(4),
            Duration::from_millis(3970),
            Instant::now(),
            None,
        )
        .await,
        [Err(StatusCode::REQUEST_TIMEOUT); 2],
    );
}

#[tokio::test]
async fn queued_waiters_can_use_the_configured_budget() {
    assert_eq!(
        queue_results(Duration::from_secs(4), Duration::ZERO).await,
        [Ok(()), Ok(())],
    );
}

#[tokio::test]
async fn queue_short_timeout_still_rejects_waiters() {
    assert_eq!(
        queue_results(Duration::from_millis(30), Duration::ZERO).await,
        [Err(StatusCode::REQUEST_TIMEOUT); 2],
    );
}

#[tokio::test]
async fn already_expired_queue_entries_are_rejected() {
    assert_eq!(
        queue_results(Duration::from_secs(4), Duration::from_secs(5)).await,
        [Err(StatusCode::REQUEST_TIMEOUT); 2],
    );
}

#[tokio::test]
async fn time_already_spent_in_queue_is_not_granted_again() {
    assert_eq!(
        queue_results(Duration::from_secs(4), Duration::from_millis(3970)).await,
        [Err(StatusCode::REQUEST_TIMEOUT); 2],
    );
}

#[tokio::test]
async fn cancelled_queued_request_stops_waiting_for_a_token() {
    let bucket = Arc::new(TokenBucket::new(1, 1));
    bucket.try_acquire(1.0).await.unwrap();
    let (tx, rx) = mpsc::channel(1);
    let (permit_tx, permit_rx) = oneshot::channel();
    tx.send(QueuedRequest {
        queued_at: Instant::now(),
        permit_tx,
    })
    .await
    .unwrap();
    drop(tx);

    QueueProcessor::new(bucket.clone(), rx, Duration::from_secs(4))
        .run()
        .await;
    // The processor has dequeued the request and spawned the token waiter.
    assert_eq!(Arc::strong_count(&bucket), 2);
    drop(permit_rx);

    // The waiter must exit without a token refill or reaching its deadline.
    tokio::time::timeout(Duration::from_millis(250), async {
        while Arc::strong_count(&bucket) != 1 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("dropping the receiver must stop the queued waiter");
    bucket.return_tokens(1.0).await;
    assert!(bucket.try_acquire(1.0).await.is_ok());
}

#[tokio::test]
async fn failed_permit_delivery_returns_the_acquired_token() {
    let bucket = TokenBucket::new(1, 1);
    bucket.try_acquire(1.0).await.unwrap();
    let (permit_tx, permit_rx) = oneshot::channel();
    drop(permit_rx);

    QueueProcessor::deliver_permit(&bucket, permit_tx).await;
    assert!(bucket.try_acquire(1.0).await.is_ok());
}
