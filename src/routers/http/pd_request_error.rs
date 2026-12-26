//! Request-level P/D failures and the dispatch boundary that defers their
//! capture. Generic formatting omits upstream body data.
use super::pd_types::PendingPrefill;
use crate::metrics::RouterMetrics;
use crate::program_scheduling::ScheduleError;
use crate::routers::header_utils::preserve_response_headers;
use axum::{
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use bytes::{Bytes, BytesMut};
use futures_util::{Stream, StreamExt};
use serde_json::{json, Value};
use std::{borrow::Cow, fmt, future::Future};

pub(super) const MAX_UPSTREAM_ERROR_BODY_BYTES: usize = 64 * 1024;
const ERROR_BODY_CAPTURE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(1);

#[derive(Clone, Copy, Debug)]
pub(super) enum PdPhase {
    Prefill,
    Decode,
}
impl fmt::Display for PdPhase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TransportErrorKind {
    Timeout,
    Connection,
    Other,
}
pub(super) fn classify_transport(error: &reqwest::Error) -> TransportErrorKind {
    if error.is_timeout() {
        TransportErrorKind::Timeout
    } else if error.is_connect() {
        TransportErrorKind::Connection
    } else {
        TransportErrorKind::Other
    }
}

/// Explicit policy supplied by the P/D caller to the generic HTTP tracer.
pub(super) fn pd_error_description(error: &reqwest::Error) -> &'static str {
    if error.is_builder() {
        return "P/D request construction failed";
    }
    match classify_transport(error) {
        TransportErrorKind::Timeout => "P/D upstream timeout",
        TransportErrorKind::Connection => "P/D upstream connection failed",
        TransportErrorKind::Other => "P/D upstream transport failed",
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ErrorBodyState {
    Skipped,
    Complete,
    LimitExceeded,
    CaptureTimedOut,
    ReadFailed { kind: TransportErrorKind },
}
pub(super) struct UpstreamHttpError {
    phase: PdPhase,
    status: StatusCode,
    headers: HeaderMap,
    body: Bytes,
    body_state: ErrorBodyState,
}
#[derive(Debug)]
pub(super) struct TransportError {
    phase: PdPhase,
    kind: TransportErrorKind,
}
#[derive(Debug)]
pub(super) enum InternalErrorReason {
    MoriIoTransferModeMissing,
    SerializeRequest,
    SerializeResponse,
    BuildResponse,
    RequestBuilder { phase: PdPhase },
}
#[derive(Debug)]
pub(super) enum PdRequestError {
    ProgramQueueTimeout,
    ProgramTargetChanged,
    UpstreamHttp(Box<UpstreamHttpError>),
    Transport(TransportError),
    Protocol { phase: PdPhase },
    InvalidMooncakeHandoff,
    Internal(InternalErrorReason),
}
impl PdRequestError {
    pub(super) fn from_reqwest(phase: PdPhase, error: reqwest::Error) -> Self {
        if error.is_builder() {
            Self::Internal(InternalErrorReason::RequestBuilder { phase })
        } else {
            Self::Transport(TransportError {
                phase,
                kind: classify_transport(&error),
            })
        }
    }
    pub(super) fn protocol(phase: PdPhase) -> Self {
        Self::Protocol { phase }
    }
    pub(super) fn phase(&self) -> Option<PdPhase> {
        match self {
            Self::UpstreamHttp(e) => Some(e.phase),
            Self::Transport(e) => Some(e.phase),
            Self::Protocol { phase }
            | Self::Internal(InternalErrorReason::RequestBuilder { phase }) => Some(*phase),
            Self::InvalidMooncakeHandoff => Some(PdPhase::Prefill),
            Self::ProgramQueueTimeout | Self::ProgramTargetChanged | Self::Internal(_) => None,
        }
    }
    fn status(&self) -> StatusCode {
        match self {
            Self::ProgramQueueTimeout => StatusCode::TOO_MANY_REQUESTS,
            Self::ProgramTargetChanged => StatusCode::SERVICE_UNAVAILABLE,
            Self::UpstreamHttp(error) => error.status,
            Self::Transport(TransportError {
                kind: TransportErrorKind::Timeout,
                ..
            }) => StatusCode::GATEWAY_TIMEOUT,
            Self::Transport(_) | Self::InvalidMooncakeHandoff => StatusCode::BAD_GATEWAY,
            Self::Protocol { .. } | Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
    /// Internal classification and controlled fallback message. Public error
    /// types are mapped independently when rendering the response.
    fn public_fields(&self) -> (&'static str, String) {
        match self {
            Self::ProgramTargetChanged => (
                "program_target_changed",
                "PD target changed during dispatch".into(),
            ),
            Self::ProgramQueueTimeout => (
                "program_queue_timeout",
                ScheduleError::QueueTimeout.to_string(),
            ),
            Self::UpstreamHttp(e) => (
                "upstream_http_error",
                format!(
                    "Upstream {} request failed (HTTP {}).",
                    e.phase,
                    e.status.as_u16()
                ),
            ),
            Self::Transport(TransportError {
                phase,
                kind: TransportErrorKind::Timeout,
            }) => (
                "upstream_timeout",
                format!("Upstream {phase} request timed out."),
            ),
            Self::Transport(TransportError { phase, .. }) => (
                "upstream_transport_error",
                format!("Unable to communicate with the upstream {phase} service."),
            ),
            Self::InvalidMooncakeHandoff => (
                "upstream_protocol_error",
                "Upstream prefill returned no valid Mooncake V2 KV handoff.".into(),
            ),
            Self::Protocol { phase } => (
                "upstream_protocol_error",
                format!("Upstream {phase} response did not satisfy the required protocol."),
            ),
            Self::Internal(_) => (
                "internal_error",
                "The router could not complete the request.".into(),
            ),
        }
    }
}
impl fmt::Display for PdRequestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.public_fields().1)
    }
}
// No raw source chain: generic error reporters must remain safe as well.
impl std::error::Error for PdRequestError {}
impl fmt::Debug for UpstreamHttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UpstreamHttpError")
            .field("phase", &self.phase)
            .field("status", &self.status.as_u16())
            .field("saved_bytes", &self.body.len())
            .field("body_state", &self.body_state)
            .finish()
    }
}
/// Rendering records one failure event and one returned-failure observation. Internal
/// metric classifications are independent of the public OpenAI error types.
impl IntoResponse for PdRequestError {
    fn into_response(self) -> Response {
        if matches!(self, Self::ProgramQueueTimeout | Self::ProgramTargetChanged) {
            return (self.status(), self.public_fields().1).into_response();
        }
        if self.status().is_client_error() {
            tracing::debug!(error = %self, details = ?self, "P/D request failed");
        } else {
            tracing::warn!(error = %self, details = ?self, "P/D request failed");
        }
        let (kind, message) = self.public_fields();
        let phase = match &self {
            Self::UpstreamHttp(e) => e.phase.to_string(),
            Self::Transport(e) => e.phase.to_string(),
            Self::Protocol { phase } => phase.to_string(),
            Self::InvalidMooncakeHandoff => PdPhase::Prefill.to_string(),
            Self::ProgramQueueTimeout | Self::ProgramTargetChanged | Self::Internal(_) => {
                "router".to_owned()
            }
        };
        metrics::counter!("vllm_router_pd_phase_errors_total", "phase" => phase, "error_type" => kind).increment(1);
        let status = self.status();
        let public_type = if status == StatusCode::TOO_MANY_REQUESTS {
            "rate_limit_error"
        } else if status.is_client_error() {
            "invalid_request_error"
        } else {
            "server_error"
        };
        let mut detail = json!({
            "message": message,
            "type": public_type,
            "code": status.as_u16().to_string(),
        });
        if let Self::UpstreamHttp(error) = &self {
            if let Some(upstream) = error.client_detail() {
                detail["message"] = json!(format!(
                    "{} {}",
                    message,
                    bounded_diagnostic(upstream["message"].as_str().unwrap())
                ));
                if let Some(param) = upstream.get("param").and_then(Value::as_str) {
                    detail["param"] = json!(bounded_diagnostic(param));
                }
                match upstream.get("code") {
                    Some(Value::String(code)) => detail["code"] = json!(bounded_diagnostic(code)),
                    Some(Value::Number(code)) => detail["code"] = json!(code.to_string()),
                    _ => {}
                }
            }
        }
        let mut response = (status, Json(json!({"error": detail}))).into_response();
        if let Self::UpstreamHttp(error) = self {
            response.headers_mut().extend(error.headers);
        }
        response
    }
}

impl UpstreamHttpError {
    /// Retain actionable client diagnostics only for a complete JSON 4xx.
    /// Unknown fields never enter the public response or generic formatting.
    fn client_detail(&self) -> Option<Value> {
        if !self.status.is_client_error() || self.body_state != ErrorBodyState::Complete {
            return None;
        }
        let body: Value = serde_json::from_slice(&self.body).ok()?;
        let error = body.get("error")?.as_object()?;
        error.get("message")?.as_str()?;
        Some(Value::Object(error.clone()))
    }
}

// Include the truncation marker in the byte limit and preserve UTF-8 boundaries.
fn bounded_diagnostic(value: &str) -> Cow<'_, str> {
    const LIMIT: usize = 2048;
    const ELLIPSIS: &str = "…";
    if value.len() <= LIMIT {
        return Cow::Borrowed(value);
    }
    let mut end = LIMIT - ELLIPSIS.len();
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    Cow::Owned(format!("{}{ELLIPSIS}", &value[..end]))
}

fn valid_delay(text: &str) -> bool {
    text.bytes().all(|c| c.is_ascii_digit()) && text.parse::<u64>().is_ok()
}

// The SDK also accepts fractional milliseconds. Keep the integer overflow
// bound and do not broaden the standard Retry-After grammar.
fn valid_delay_ms(text: &str) -> bool {
    match text.split_once('.') {
        None => valid_delay(text),
        Some((whole, fraction)) => {
            valid_delay(whole)
                && !fraction.is_empty()
                && fraction.bytes().all(|c| c.is_ascii_digit())
        }
    }
}

fn is_json_media_type(text: &str) -> bool {
    text.split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .parse::<mime::Mime>()
        .is_ok_and(|m| {
            m.type_() == mime::APPLICATION
                && (m.suffix() == Some(mime::JSON)
                    || (m.suffix().is_none() && m.subtype() == mime::JSON))
        })
}

// Accept only delay-seconds or a round-tripped HTTP-date. chrono is already a
// direct dependency; no dependency/lockfile change is needed for this header.
fn valid_retry_after(value: &HeaderValue) -> bool {
    let Ok(text) = value.to_str() else {
        return false;
    };
    if valid_delay(text) {
        return true;
    }
    [
        "%a, %d %b %Y %H:%M:%S GMT",
        "%A, %d-%b-%y %H:%M:%S GMT",
        "%a %b %e %H:%M:%S %Y",
    ]
    .iter()
    .any(|format| {
        chrono::NaiveDateTime::parse_from_str(text, format)
            .is_ok_and(|date| date.format(format).to_string() == text)
    })
}

async fn capture_body<S>(stream: S) -> (Bytes, ErrorBodyState)
where
    S: Stream<Item = Result<Bytes, TransportErrorKind>>,
{
    futures_util::pin_mut!(stream);
    let mut body = BytesMut::new();
    let deadline = tokio::time::Instant::now() + ERROR_BODY_CAPTURE_TIMEOUT;
    loop {
        // One deadline for the whole capture, including EOF at the exact limit.
        // The upstream request timeout remains active and may expire sooner.
        let chunk = match tokio::time::timeout_at(deadline, stream.next()).await {
            Ok(Some(chunk)) => chunk,
            Ok(None) => return (body.freeze(), ErrorBodyState::Complete),
            Err(_) => return (body.freeze(), ErrorBodyState::CaptureTimedOut),
        };
        let chunk = match chunk {
            Ok(chunk) => chunk,
            Err(kind) => return (body.freeze(), ErrorBodyState::ReadFailed { kind }),
        };
        let remaining = MAX_UPSTREAM_ERROR_BODY_BYTES - body.len();
        // Copy only the saved prefix; never retain a giant chunk's allocation.
        body.extend_from_slice(&chunk[..chunk.len().min(remaining)]);
        if chunk.len() > remaining {
            return (body.freeze(), ErrorBodyState::LimitExceeded);
        }
    }
}

pub(super) async fn capture_upstream_error(
    phase: PdPhase,
    response: reqwest::Response,
) -> PdRequestError {
    if response.status().is_success() {
        return PdRequestError::protocol(phase);
    }
    let status = response.status();
    let upstream = preserve_response_headers(response.headers());
    let mut headers = HeaderMap::new();
    if let Some(value) = upstream
        .get(header::RETRY_AFTER)
        .filter(|v| valid_retry_after(v))
    {
        headers.insert(header::RETRY_AFTER, value.clone());
    }
    if let Some(value) = upstream
        .get("retry-after-ms")
        .filter(|v| v.to_str().is_ok_and(valid_delay_ms))
    {
        headers.insert("retry-after-ms", value.clone());
    }
    // Retain all challenges or allowed methods only for the matching status.
    let status_header = match status {
        StatusCode::UNAUTHORIZED => Some(header::WWW_AUTHENTICATE),
        StatusCode::METHOD_NOT_ALLOWED => Some(header::ALLOW),
        _ => None,
    };
    if let Some(name) = status_header {
        for value in upstream.get_all(&name) {
            headers.append(name.clone(), value.clone());
        }
    }
    // Honor an explicit opt-out without enabling retries for other errors.
    if upstream.get("x-should-retry").is_some_and(|v| v == "false") {
        headers.insert("x-should-retry", HeaderValue::from_static("false"));
    }
    // Only JSON 4xx bodies can supply client diagnostics. Drop other bodies
    // immediately so a stalled worker cannot delay the known status.
    let capture = status.is_client_error()
        && upstream
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(is_json_media_type);
    let (body, body_state) = if !capture {
        (Bytes::new(), ErrorBodyState::Skipped)
    } else if response
        .content_length()
        .is_some_and(|len| len > MAX_UPSTREAM_ERROR_BODY_BYTES as u64)
    {
        (Bytes::new(), ErrorBodyState::LimitExceeded)
    } else {
        capture_body(
            response
                .bytes_stream()
                .map(|chunk| chunk.map_err(|e| classify_transport(&e))),
        )
        .await
    };
    // IntoResponse logs the safe Debug representation, including capture
    // metadata. The body may echo caller input and must stay out of logs.
    PdRequestError::UpstreamHttp(Box::new(UpstreamHttpError {
        phase,
        status,
        headers,
        body,
        body_state,
    }))
}

/// Stream failures occur after commitment: terminate without synthesizing SSE.
pub(super) fn decode_stream(
    source: impl Stream<Item = Result<Bytes, reqwest::Error>>,
) -> impl Stream<Item = Result<Bytes, PdRequestError>> {
    source.map(|chunk| {
        chunk.map_err(|e| {
            let error = PdRequestError::from_reqwest(PdPhase::Decode, e);
            tracing::warn!(error = %error, "P/D stream terminated");
            error
        })
    })
}

/// A failure known at headers. Callers preserve their original load and metric
/// boundaries when deciding when to resolve the body.
pub(super) enum PdDispatchError {
    Classified(PdRequestError),
    Http {
        phase: PdPhase,
        response: Box<reqwest::Response>,
        prefill: Option<PendingPrefill>,
    },
}
impl std::fmt::Debug for PdDispatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Classified(error) => error.fmt(f),
            Self::Http {
                phase, response, ..
            } => f
                .debug_struct("PendingUpstreamError")
                .field("phase", phase)
                .field("status", &response.status().as_u16())
                .finish(),
        }
    }
}
impl From<PdRequestError> for PdDispatchError {
    fn from(error: PdRequestError) -> Self {
        Self::Classified(error)
    }
}
impl PdDispatchError {
    pub(super) fn http(phase: PdPhase, response: reqwest::Response) -> Self {
        Self::Http {
            phase,
            response: Box::new(response),
            prefill: None,
        }
    }
    pub(super) async fn resolve(self) -> PdRequestError {
        match self {
            Self::Classified(error) => error,
            Self::Http {
                phase,
                response,
                prefill,
            } => {
                let error = capture_upstream_error(phase, *response).await;
                drop(prefill);
                error
            }
        }
    }
}

// Exhaustive on internal reasons: adding a reason must decide whether its
// original exit contributes to the legacy counters.
pub(super) fn records_legacy_request(error: &PdRequestError) -> bool {
    match error {
        PdRequestError::ProgramQueueTimeout | PdRequestError::ProgramTargetChanged => false,
        PdRequestError::Internal(reason) => match reason {
            InternalErrorReason::MoriIoTransferModeMissing
            | InternalErrorReason::SerializeRequest => false,
            // Defensive: current finalizers run after request metrics have
            // already been recorded; the once-only guard makes this a no-op.
            InternalErrorReason::SerializeResponse
            | InternalErrorReason::BuildResponse
            | InternalErrorReason::RequestBuilder { .. } => true,
        },
        _ => true,
    }
}

/// Poll both legs, but Prefill's complete validation gates the response. If D
/// completes first its response is held (backpressure, no output buffering).
/// Dropping this future drops both sends; P failure immediately drops pending D.
pub(super) async fn prefill_first<P, D, T>(
    prefill: P,
    decode: D,
) -> Result<(T, reqwest::Response), PdDispatchError>
where
    P: Future<Output = Result<T, PdDispatchError>>,
    D: Future<Output = Result<reqwest::Response, reqwest::Error>>,
{
    tokio::pin!(prefill, decode);
    tokio::select! {
        biased;
        p = &mut prefill => {
            let p = p?;
            let d = decode.await.map_err(|e| PdRequestError::from_reqwest(PdPhase::Decode, e))?;
            Ok((p, d))
        }
        d = &mut decode => {
            let p = prefill.await?;
            Ok((p, d.map_err(|e| PdRequestError::from_reqwest(PdPhase::Decode, e))?))
        }
    }
}

/// Record at the legacy response-header/error boundary, at most once.
/// Dropping an unfinished request does not add a terminal observation.
pub(super) struct RequestMetrics<'a> {
    route: &'a str,
    start: std::time::Instant,
    recorded: bool,
}
impl<'a> RequestMetrics<'a> {
    pub(super) fn new(route: &'a str) -> Self {
        Self {
            route,
            start: std::time::Instant::now(),
            recorded: false,
        }
    }
    /// Returns true only for the first observation. Response-body failures
    /// must not count the request or its worker error a second time.
    pub(super) fn record(&mut self) -> bool {
        if self.recorded {
            return false;
        }
        self.recorded = true;
        crate::metrics::RouterMetrics::record_pd_request(self.route);
        crate::metrics::RouterMetrics::record_pd_request_duration(self.route, self.start.elapsed());
        true
    }
}

impl RequestMetrics<'_> {
    pub(super) fn record_failure(&mut self, error: &PdDispatchError, prefill: &str, decode: &str) {
        let phase = match error {
            PdDispatchError::Http { phase, .. } => Some(*phase),
            PdDispatchError::Classified(error) => {
                if !records_legacy_request(error) {
                    return;
                }
                error.phase()
            }
        };
        if self.record() {
            match phase {
                Some(PdPhase::Prefill) => RouterMetrics::record_pd_prefill_error(prefill),
                Some(PdPhase::Decode) => RouterMetrics::record_pd_decode_error(decode),
                None => {}
            }
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use std::{
        pin::Pin,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
        task::{Context, Poll},
    };

    #[test]
    fn internal_diagnostics_are_specific_but_public_messages_are_stable() {
        for (reason, name, records_request) in [
            (
                InternalErrorReason::MoriIoTransferModeMissing,
                "MoriIoTransferModeMissing",
                false,
            ),
            (
                InternalErrorReason::SerializeRequest,
                "SerializeRequest",
                false,
            ),
            (
                InternalErrorReason::SerializeResponse,
                "SerializeResponse",
                true,
            ),
            (InternalErrorReason::BuildResponse, "BuildResponse", true),
            (
                InternalErrorReason::RequestBuilder {
                    phase: PdPhase::Decode,
                },
                "RequestBuilder",
                true,
            ),
        ] {
            let error = PdRequestError::Internal(reason);
            assert!(format!("{error:?}").contains(name));
            assert_eq!(records_legacy_request(&error), records_request);
            assert_eq!(
                error.public_fields(),
                (
                    "internal_error",
                    "The router could not complete the request.".to_owned()
                )
            );
            assert_eq!(error.status(), StatusCode::INTERNAL_SERVER_ERROR);
            assert!(std::error::Error::source(&error).is_none());
        }
    }

    struct Chunks {
        chunks: std::collections::VecDeque<Result<Bytes, TransportErrorKind>>,
        polls: Arc<AtomicUsize>,
        drops: Arc<AtomicUsize>,
    }
    impl Stream for Chunks {
        type Item = Result<Bytes, TransportErrorKind>;
        fn poll_next(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            self.polls.fetch_add(1, Ordering::SeqCst);
            Poll::Ready(self.chunks.pop_front())
        }
    }
    impl Drop for Chunks {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[tokio::test]
    async fn bounded_bytes_and_exact_eof() {
        for size in [0, 1, 65535, 65536, 65537, 1_000_000] {
            for chunk_size in [1, 8192, 2_000_000] {
                let data = vec![0xff; size];
                let polls = Arc::new(AtomicUsize::new(0));
                let drops = Arc::new(AtomicUsize::new(0));
                let stream = Chunks {
                    chunks: data
                        .chunks(chunk_size)
                        .map(|c| Ok(Bytes::copy_from_slice(c)))
                        .collect(),
                    polls: polls.clone(),
                    drops: drops.clone(),
                };
                let (body, state) = capture_body(stream).await;
                assert_eq!(body.len(), size.min(MAX_UPSTREAM_ERROR_BODY_BYTES));
                assert_eq!(
                    state,
                    if size > 65536 {
                        ErrorBodyState::LimitExceeded
                    } else {
                        ErrorBodyState::Complete
                    }
                );
                let expected_polls = if size > 65536 {
                    65536 / chunk_size + 1
                } else {
                    size.div_ceil(chunk_size) + 1
                };
                assert_eq!(polls.load(Ordering::SeqCst), expected_polls);
                assert_eq!(drops.load(Ordering::SeqCst), 1);
            }
        }
        let utf8 = "中".repeat(21846).into_bytes();
        let (body, state) =
            capture_body(futures_util::stream::iter([Ok(Bytes::from(utf8.clone()))])).await;
        assert_eq!(&body[..], &utf8[..65536]);
        assert_eq!(state, ErrorBodyState::LimitExceeded);
        assert!(std::str::from_utf8(&body).is_err());
    }
    #[tokio::test]
    async fn capture_deadline_bounds_stalls_and_does_not_reset_per_chunk() {
        for size in [0, MAX_UPSTREAM_ERROR_BODY_BYTES] {
            let drops = Arc::new(AtomicUsize::new(0));
            let prefix = Chunks {
                chunks: [Ok(Bytes::from(vec![b'x'; size]))].into(),
                polls: Arc::default(),
                drops: drops.clone(),
            };
            let source = prefix.chain(futures_util::stream::pending());
            let (body, state) =
                tokio::time::timeout(std::time::Duration::from_secs(2), capture_body(source))
                    .await
                    .expect("capture must not wait for the request timeout");
            assert_eq!(body.len(), size);
            assert_eq!(state, ErrorBodyState::CaptureTimedOut);
            assert_eq!(drops.load(Ordering::SeqCst), 1);
        }
        let source = futures_util::stream::unfold(0, |n| async move {
            tokio::time::sleep(std::time::Duration::from_millis(60)).await;
            Some((Ok(Bytes::from_static(b"x")), n + 1))
        });
        let (body, state) =
            tokio::time::timeout(std::time::Duration::from_secs(2), capture_body(source))
                .await
                .expect("incoming chunks must not extend the deadline");
        assert!(!body.is_empty());
        assert_eq!(state, ErrorBodyState::CaptureTimedOut);
    }

    #[tokio::test]
    async fn read_failure_keeps_prefix() {
        for kind in [
            TransportErrorKind::Timeout,
            TransportErrorKind::Connection,
            TransportErrorKind::Other,
        ] {
            let (bytes, state) = capture_body(futures_util::stream::iter([
                Ok(Bytes::from_static(b"prefix")),
                Err(kind),
                Ok(Bytes::from_static(b"never")),
            ]))
            .await;
            assert_eq!(&bytes[..], b"prefix");
            assert_eq!(state, ErrorBodyState::ReadFailed { kind });
        }
    }
    #[test]
    fn status_envelope_and_formatting_never_include_upstream_data() {
        for phase in [PdPhase::Prefill, PdPhase::Decode] {
            // Representative non-success classes and the upper status boundary.
            for code in [100, 300, 400, 429, 500, 503, 599] {
                let status = StatusCode::from_u16(code).unwrap();
                let mut headers = HeaderMap::new();
                headers.insert(
                    header::CONTENT_TYPE,
                    HeaderValue::from_static("secret-host"),
                );
                let error = PdRequestError::UpstreamHttp(Box::new(UpstreamHttpError {
                    phase,
                    status,
                    headers,
                    body: Bytes::from_static(b"Traceback /private/secret secret-host"),
                    body_state: ErrorBodyState::Complete,
                }));
                assert_eq!(error.status(), status);
                for formatted in [
                    format!("{error}"),
                    format!("{error:?}"),
                    crate::routers::http::pd_types::error_chain(&error),
                ] {
                    assert!(!formatted.contains("secret"));
                    assert!(formatted.len() < 1024);
                }
                assert_eq!(std::error::Error::source(&error).map(|_| ()), None);
            }
            for (kind, code) in [
                (TransportErrorKind::Timeout, 504),
                (TransportErrorKind::Connection, 502),
                (TransportErrorKind::Other, 502),
            ] {
                assert_eq!(
                    PdRequestError::Transport(TransportError { phase, kind })
                        .status()
                        .as_u16(),
                    code
                );
            }
            assert_eq!(
                PdRequestError::protocol(phase).status(),
                StatusCode::INTERNAL_SERVER_ERROR
            );
        }
        assert_eq!(
            PdRequestError::Internal(InternalErrorReason::SerializeRequest).status(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
    }
    #[tokio::test]
    async fn status_headers_are_scoped_and_respect_connection() {
        for (status, connection, challenges, methods) in [
            (401, "close", 2, 0),
            (405, "close", 0, 1),
            (401, "WWW-Authenticate", 0, 0),
            (405, "allow", 0, 0),
            (503, "close", 0, 0),
        ] {
            let response = http::Response::builder()
                .status(status)
                .header("connection", connection)
                .header("www-authenticate", "Bearer")
                .header("www-authenticate", "Basic")
                .header("allow", "GET, POST")
                .body(Bytes::new())
                .unwrap();
            let response = capture_upstream_error(PdPhase::Decode, response.into())
                .await
                .into_response();
            let headers = response.headers();
            assert_eq!(
                headers.get_all(header::WWW_AUTHENTICATE).iter().count(),
                challenges
            );
            assert_eq!(headers.get_all(header::ALLOW).iter().count(), methods);
            if methods > 0 {
                assert_eq!(headers[header::ALLOW], "GET, POST");
            }
        }
    }

    #[tokio::test]
    async fn retry_after_ms_is_validated_after_connection_filtering() {
        for (value, connection, keep) in [
            ("2200", "close", true),
            ("2200.0", "close", true),
            ("2200.5", "close", true),
            ("0.25", "close", true),
            ("2200.5", "Retry-After-Ms", false),
            ("-0.5", "close", false),
            ("1.2.3", "close", false),
            ("inf", "close", false),
            ("0", "close", true),
            ("2200", "Retry-After-Ms", false),
            ("-1", "close", false),
            ("18446744073709551616", "close", false),
            ("NaN", "close", false),
            ("", "close", false),
        ] {
            let upstream = http::Response::builder()
                .status(429)
                .header("retry-after-ms", value)
                .header("connection", connection)
                .body(Bytes::new())
                .unwrap();
            let response = capture_upstream_error(PdPhase::Decode, upstream.into())
                .await
                .into_response();
            assert_eq!(
                response
                    .headers()
                    .get("retry-after-ms")
                    .map(HeaderValue::as_bytes),
                keep.then_some(value.as_bytes())
            );
        }
    }

    #[tokio::test]
    async fn retry_opt_out_and_long_delays_are_end_to_end_only() {
        for (status, opt_out, connection, keep_delay, keep_opt_out) in [
            (503, "false", "close", true, true),
            (429, "true", "close", true, false),
            (429, "invalid", "close", true, false),
            (429, "false", "Retry-After, X-Should-Retry", false, false),
        ] {
            let upstream = http::Response::builder()
                .status(status)
                .header("retry-after", "172800")
                .header("x-should-retry", opt_out)
                .header("connection", connection)
                .body(Bytes::new())
                .unwrap();
            let response = capture_upstream_error(PdPhase::Decode, upstream.into())
                .await
                .into_response();
            assert_eq!(
                response
                    .headers()
                    .get("retry-after")
                    .map(HeaderValue::as_bytes),
                keep_delay.then_some("172800".as_bytes())
            );
            assert_eq!(
                response
                    .headers()
                    .get("x-should-retry")
                    .map(HeaderValue::as_bytes),
                keep_opt_out.then_some("false".as_bytes())
            );
        }
    }

    #[tokio::test]
    async fn capture_and_renderer_enforce_header_allowlist() {
        for (retry, keep) in [
            ("5", true),
            ("Sun, 06 Nov 1994 08:49:37 GMT", true),
            ("secret-host", false),
        ] {
            for size in [0, 65537] {
                let upstream = http::Response::builder()
                    .status(429)
                    .header("retry-after", retry)
                    .header("content-type", "text/html")
                    .header("content-length", "999999")
                    .header("content-encoding", "gzip")
                    .header("set-cookie", "secret")
                    .header("www-authenticate", "secret")
                    .header("connection", "keep-alive")
                    .header("x-request-id", "secret-host")
                    .body(Bytes::from(vec![0xff; size]))
                    .unwrap();
                let error =
                    capture_upstream_error(PdPhase::Decode, reqwest::Response::from(upstream))
                        .await;
                let PdRequestError::UpstreamHttp(ref e) = error else {
                    panic!("expected HTTP error");
                };
                assert_eq!(e.headers.len(), usize::from(keep));
                assert_eq!(e.body_state, ErrorBodyState::Skipped);
                let response = error.into_response();
                assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
                assert_eq!(response.headers()[header::CONTENT_TYPE], "application/json");
                assert_eq!(response.headers().contains_key(header::RETRY_AFTER), keep);
                if keep {
                    assert_eq!(response.headers()[header::RETRY_AFTER], retry);
                }
                for header in [
                    "content-length",
                    "content-encoding",
                    "set-cookie",
                    "www-authenticate",
                    "connection",
                    "x-request-id",
                ] {
                    assert!(!response.headers().contains_key(header));
                }
            }
        }
        // Extend this renderer test rather than duplicate the routing matrix.
        for (status, content_type, body, code, retained) in [
            (400, "application/json; charset=utf-8", json!({"error":{"message":"bad max_tokens", "param":"max_tokens", "code":"context_length", "type":"private", "traceback":"private-detail"}}).to_string(), "context_length", true),
            (429, "Application/JSON", json!({"error":{"message":"retry later", "code":429}}).to_string(), "429", true),
            (429, "Application/Problem+JSON; charset=utf-8", json!({"error":{"message":"quota", "code":"quota_exceeded","param":"requests"}}).to_string(), "quota_exceeded", true),
            (429, "text/problem+json", json!({"error":{"message":"quota"}}).to_string(), "429", false),
            (422, "application/json", json!({"error":{"message":"invalid input", "param":7, "code":null}}).to_string(), "422", true),
            (400, "application/json", "invalid JSON".to_owned(), "400", false),
            (400, "application/json", json!({"error":{"message":7}}).to_string(), "400", false),
            (400, "text/html", json!({"error":{"message":"not a JSON media type"}}).to_string(), "400", false),
            (503, "application/json", json!({"error":{"message":"CUDA OOM"}}).to_string(), "503", false),
        ] {
            let upstream = http::Response::builder().status(status)
                .header("content-type", content_type).header("retry-after", "5")
                .body(Bytes::from(body.clone())).unwrap();
            let response = capture_upstream_error(PdPhase::Prefill, reqwest::Response::from(upstream))
                .await.into_response();
            assert_eq!(response.status().as_u16(), status);
            assert_eq!(response.headers()["retry-after"], "5");
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            let parsed: crate::protocols::spec::ErrorResponse = serde_json::from_slice(&bytes).unwrap();
            let expected_type = if status == 429 { "rate_limit_error" } else if status < 500 { "invalid_request_error" } else { "server_error" };
            assert_eq!(parsed.error.error_type, expected_type);
            assert_eq!(parsed.error.code.as_deref(), Some(code));
            let prefix = format!("Upstream prefill request failed (HTTP {status}).");
            if retained {
                let source: Value = serde_json::from_str(&body).unwrap();
                assert_eq!(parsed.error.message, format!("{prefix} {}", source["error"]["message"].as_str().unwrap()));
                assert_eq!(parsed.error.param.as_deref(), source["error"]["param"].as_str());
            } else {
                assert_eq!(parsed.error.message, prefix);
            }
            assert!(!String::from_utf8_lossy(&bytes).contains("private-detail"));
        }
        for body_state in [
            ErrorBodyState::LimitExceeded,
            ErrorBodyState::CaptureTimedOut,
            ErrorBodyState::ReadFailed {
                kind: TransportErrorKind::Timeout,
            },
        ] {
            let mut headers = HeaderMap::new();
            headers.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            );
            let error = UpstreamHttpError {
                phase: PdPhase::Prefill,
                status: StatusCode::BAD_REQUEST,
                headers,
                body: Bytes::from_static(b"{\"error\":{\"message\":\"incomplete\"}}"),
                body_state,
            };
            assert!(error.client_detail().is_none());
        }
        let success = reqwest::Response::from(http::Response::new(Bytes::new()));
        assert!(matches!(
            capture_upstream_error(PdPhase::Prefill, success).await,
            PdRequestError::Protocol {
                phase: PdPhase::Prefill
            }
        ));
    }

    #[tokio::test]
    async fn public_diagnostic_limit_preserves_unicode_boundaries() {
        for message in [
            "a".repeat(2049),
            "界".repeat(1000),
            "😀".repeat(1000),
            "short".into(),
        ] {
            let upstream = http::Response::builder()
                .status(400)
                .header("content-type", "application/json")
                .body(Bytes::from(
                    json!({"error": {"message": message, "param": message, "code": message}})
                        .to_string(),
                ))
                .unwrap();
            let response =
                capture_upstream_error(PdPhase::Prefill, reqwest::Response::from(upstream))
                    .await
                    .into_response();
            let body = axum::body::to_bytes(response.into_body(), 8192)
                .await
                .unwrap();
            let parsed: crate::protocols::spec::ErrorResponse =
                serde_json::from_slice(&body).unwrap();
            let diagnostic = parsed
                .error
                .message
                .strip_prefix("Upstream prefill request failed (HTTP 400). ")
                .unwrap();
            for value in [
                diagnostic,
                parsed.error.param.as_deref().unwrap(),
                parsed.error.code.as_deref().unwrap(),
            ] {
                assert!(value.len() <= 2048);
                if message.len() > 2048 {
                    let prefix = value.strip_suffix('…').expect("truncation marker");
                    assert!(message.starts_with(prefix));
                    let next = message[prefix.len()..].chars().next().unwrap();
                    assert!(value.len() + next.len_utf8() > 2048);
                } else {
                    assert_eq!(value, message);
                }
            }
        }
    }

    #[test]
    fn retry_after_is_strict() {
        for value in [
            "0",
            "5",
            "86400",
            "172800",
            "18446744073709551615",
            "Sun, 06 Nov 1994 08:49:37 GMT",
            "Sunday, 06-Nov-94 08:49:37 GMT",
            "Sun Nov  6 08:49:37 1994",
        ] {
            assert!(
                valid_retry_after(&HeaderValue::from_str(value).unwrap()),
                "{value}"
            );
        }
        for value in [
            "",
            "-1",
            "99999999999999999999",
            "+5",
            " 5",
            "5 ",
            "1.2",
            "retry-secret-host",
            "Sun, 99 Nov 1994 08:49:37 GMT",
        ] {
            assert!(
                !valid_retry_after(&HeaderValue::from_str(value).unwrap()),
                "{value}"
            );
        }
    }

    #[tokio::test]
    async fn failed_prefill_and_future_drop_release_pending_legs() {
        use futures_util::FutureExt;
        struct Guard(Arc<AtomicUsize>);
        impl Drop for Guard {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        let drops = Arc::new(AtomicUsize::new(0));
        let guard = Guard(drops.clone());
        let d = futures_util::future::pending::<Result<reqwest::Response, reqwest::Error>>().map(
            move |result| {
                drop(guard);
                result
            },
        );
        let result = prefill_first(
            async { Err::<(), _>(PdRequestError::protocol(PdPhase::Prefill).into()) },
            d,
        )
        .await;
        assert!(matches!(
            result,
            Err(PdDispatchError::Classified(PdRequestError::Protocol {
                phase: PdPhase::Prefill
            }))
        ));
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        let p_guard = Guard(drops.clone());
        let d_guard = Guard(drops.clone());
        let p = futures_util::future::pending::<Result<(), PdDispatchError>>().map(move |r| {
            drop(p_guard);
            r
        });
        let d = futures_util::future::pending::<Result<reqwest::Response, reqwest::Error>>().map(
            move |r| {
                drop(d_guard);
                r
            },
        );
        let mut request = Box::pin(prefill_first(p, d));
        assert!(futures_util::poll!(&mut request).is_pending());
        drop(request);
        assert_eq!(drops.load(Ordering::SeqCst), 3);
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod network_tests {
    use super::*;
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn raw_response(
        status: u16,
        body: Vec<u8>,
        declared: usize,
        stall: bool,
    ) -> (reqwest::Response, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let task = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            while !request.ends_with(b"\r\n\r\n") {
                let mut byte = [0];
                socket.read_exact(&mut byte).await.unwrap();
                request.extend_from_slice(&byte);
                assert!(request.len() < 8192);
            }
            socket.write_all(format!("HTTP/1.1 {status} Error\r\nContent-Length: {declared}\r\nRetry-After: 5\r\nContent-Type: application/json\r\nContent-Encoding: gzip\r\nSet-Cookie: secret\r\n\r\n").as_bytes()).await.unwrap();
            socket.write_all(&body).await.unwrap();
            if stall {
                std::future::pending::<()>().await;
            }
        });
        let response = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_millis(150))
            .build()
            .unwrap()
            .get(url)
            .send()
            .await
            .unwrap();
        (response, task)
    }

    #[tokio::test]
    async fn real_http_read_reset_timeout_and_exact_limit_deadline() {
        for status in [429, 503] {
            for (size, declared, stall, expected) in [
                (
                    6,
                    7,
                    false,
                    ErrorBodyState::ReadFailed {
                        kind: TransportErrorKind::Other,
                    },
                ),
                (
                    6,
                    7,
                    true,
                    ErrorBodyState::ReadFailed {
                        kind: TransportErrorKind::Timeout,
                    },
                ),
                (0, 65537, true, ErrorBodyState::LimitExceeded),
                (65536, 65536, false, ErrorBodyState::Complete),
                (65537, 65537, false, ErrorBodyState::LimitExceeded),
            ] {
                let (response, task) =
                    raw_response(status, vec![0xff; size], declared, stall).await;
                let error = capture_upstream_error(PdPhase::Prefill, response).await;
                task.abort();
                let PdRequestError::UpstreamHttp(ref e) = error else {
                    panic!("HTTP status lost");
                };
                if status == 429 {
                    assert_eq!(e.body.len(), if declared > 65536 { 0 } else { size });
                    assert_eq!(e.body_state, expected);
                } else {
                    assert!(e.body.is_empty());
                    assert_eq!(e.body_state, ErrorBodyState::Skipped);
                }
                assert_eq!(e.status.as_u16(), status);
                let response = error.into_response();
                assert_eq!(response.status().as_u16(), status);
                assert_eq!(response.headers()[header::RETRY_AFTER], "5");
                assert_eq!(response.headers()[header::CONTENT_TYPE], "application/json");
                assert!(!response.headers().contains_key(header::CONTENT_ENCODING));
                assert!(!response.headers().contains_key(header::CONTENT_LENGTH));
                assert!(!response.headers().contains_key(header::SET_COOKIE));
            }
        }
    }

    #[tokio::test]
    async fn real_transport_classification_and_builder_errors() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        drop(listener);
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let error = client.get(&url).send().await.unwrap_err();
        assert_eq!(classify_transport(&error), TransportErrorKind::Connection);
        assert_eq!(
            PdRequestError::from_reqwest(PdPhase::Decode, error).status(),
            StatusCode::BAD_GATEWAY
        );
        let error = client.get("invalid secret path").send().await.unwrap_err();
        assert!(error.is_builder());
        assert!(matches!(
            PdRequestError::from_reqwest(PdPhase::Prefill, error),
            PdRequestError::Internal(InternalErrorReason::RequestBuilder { .. })
        ));
    }
}
