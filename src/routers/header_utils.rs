use axum::body::Body;
use axum::extract::Request;
use axum::http::header::{
    ACCEPT_ENCODING, AUTHORIZATION, CONTENT_ENCODING, CONTENT_LENGTH, CONTENT_TYPE,
};
use axum::http::HeaderMap;

use crate::policies::RequestHeaders;

pub use crate::otel_http::TRACE_HEADER_NAMES;

/// Copy request headers to a Vec of name-value string pairs
/// Used for forwarding headers to backend workers
pub fn copy_request_headers(req: &Request<Body>) -> Vec<(String, String)> {
    forwarded_request_headers(req.headers())
}

/// Filter the client's headers down to what may be relayed to a worker.
///
/// Hop-by-hop fields describe this connection only and must not be passed on
/// (RFC 9110 §7.6.1), nor may a field that the request's own `Connection`
/// names. `content-encoding` is deliberately kept: the request body is relayed
/// as-is, so dropping it would make the worker misread a compressed body.
fn forwarded_request_headers(headers: &HeaderMap) -> Vec<(String, String)> {
    sanitize_request_headers(headers)
        .iter()
        .filter_map(|(name, value)| {
            value
                .to_str()
                .ok()
                .map(|v| (name.to_string(), v.to_string()))
        })
        .collect()
}

/// Convert incoming request headers into the map consumed by
/// `LoadBalancingPolicy::select_worker_with_headers`: names are lowercased and
/// headers whose values are not valid UTF-8 are skipped.
pub fn to_policy_headers(headers: Option<&HeaderMap>) -> Option<RequestHeaders> {
    headers.map(|h| {
        h.iter()
            .filter_map(|(name, value)| {
                value
                    .to_str()
                    .ok()
                    .map(|v| (name.as_str().to_lowercase(), v.to_string()))
            })
            .collect()
    })
}

/// Remove connection-specific client headers while preserving repeated and
/// opaque end-to-end values for callers that can forward a HeaderMap.
pub fn sanitize_request_headers(headers: &HeaderMap) -> HeaderMap {
    let connection_fields = connection_named_fields(headers);
    let mut forwarded = HeaderMap::new();
    for (name, value) in headers {
        if should_forward_request_header(name.as_str())
            && !connection_fields
                .iter()
                .any(|field| field.eq_ignore_ascii_case(name.as_str()))
        {
            forwarded.append(name.clone(), value.clone());
        }
    }
    forwarded
}

/// Options for copying client headers onto a request whose JSON body is
/// rewritten by the router.
#[derive(Default)]
pub struct ForwardedRequestHeaders<'a> {
    /// Worker API key configured on the router. When present it replaces the
    /// client's Authorization header.
    pub api_key: Option<&'a str>,
    /// Rank selected by the router. When present it replaces a client-supplied
    /// X-data-parallel-rank.
    pub dp_rank: Option<usize>,
    /// Strip the client's Accept-Encoding and request an uncompressed body for
    /// response usage observers.
    pub identity_encoding: bool,
    /// The request body is parsed and re-serialized, so headers describing the
    /// original bytes must not be relayed.
    pub body_reencoded: bool,
    /// Router-owned headers that must not be copied from the client.
    pub router_owned: &'a [&'a str],
}

/// Copy sanitized client headers onto a forwarding request and apply the
/// router-owned auth, DP rank and encoding headers after the client values.
pub fn apply_forwarded_request_headers(
    mut request: reqwest::RequestBuilder,
    headers: Option<&HeaderMap>,
    options: ForwardedRequestHeaders<'_>,
) -> reqwest::RequestBuilder {
    if let Some(headers) = headers {
        for (name, value) in &sanitize_request_headers(headers) {
            let name_str = name.as_str();
            let stale_body_header = options.body_reencoded
                && (name == CONTENT_ENCODING
                    || matches!(
                        name_str,
                        "content-digest" | "repr-digest" | "digest" | "content-md5"
                    ));
            if name == CONTENT_LENGTH
                || name == CONTENT_TYPE
                || stale_body_header
                || (options.api_key.is_some() && name == AUTHORIZATION)
                || (options.dp_rank.is_some() && name_str == "x-data-parallel-rank")
                || (options.identity_encoding && name == ACCEPT_ENCODING)
                || options
                    .router_owned
                    .iter()
                    .any(|owned| name_str.eq_ignore_ascii_case(owned))
                || TRACE_HEADER_NAMES.contains(&name_str)
            {
                continue;
            }
            request = request.header(name, value);
        }
    }
    if options.identity_encoding {
        request = request.header(ACCEPT_ENCODING, "identity");
    }
    if let Some(key) = options.api_key {
        request = request.header(AUTHORIZATION, format!("Bearer {key}"));
    }
    if let Some(rank) = options.dp_rank {
        request = request.header("x-data-parallel-rank", rank.to_string());
    }
    request
}

/// True when a response carries a content coding other than `identity`.
///
/// Usage observers inspect the wire bytes directly, so a compressed success
/// response cannot be parsed as JSON or SSE.
pub fn has_non_identity_content_encoding(headers: &HeaderMap) -> bool {
    headers.get_all(CONTENT_ENCODING).iter().any(|value| {
        !value
            .as_bytes()
            .trim_ascii()
            .eq_ignore_ascii_case(b"identity")
    })
}

/// Identity is acceptable unless the client explicitly assigns it a zero
/// quality, or assigns zero to the wildcard without overriding it for identity.
pub(super) fn permits_identity_encoding(headers: &HeaderMap) -> bool {
    let mut has_identity = false;
    let mut wildcard_rejects_identity = false;
    for value in headers.get_all(ACCEPT_ENCODING) {
        let Ok(value) = value.to_str() else {
            return false;
        };
        for entry in value.split(',') {
            let (coding, parameters) = entry.split_once(';').unwrap_or((entry, ""));
            let coding = coding.trim();
            let identity = coding.eq_ignore_ascii_case("identity");
            if !identity && coding != "*" {
                continue;
            }
            let has_zero_quality = parameters
                .split(';')
                .filter_map(|parameter| parameter.split_once('='))
                .any(|(key, value)| {
                    key.trim().eq_ignore_ascii_case("q")
                        && value
                            .trim()
                            .parse::<f32>()
                            .is_ok_and(|quality| quality == 0.0)
                });
            if identity {
                if has_zero_quality {
                    return false;
                }
                has_identity = true;
            } else {
                wildcard_rejects_identity |= has_zero_quality;
            }
        }
    }
    has_identity || !wildcard_rejects_identity
}

/// Field names that a `Connection` header points at.
///
/// RFC 9110 §7.6.1 lets a message name extra hop-by-hop fields in its own
/// `Connection` header, and those fields must not be forwarded either. The
/// header may appear more than once and each value is a comma-separated list,
/// so every occurrence is split and trimmed. Callers compare the names
/// case-insensitively.
fn connection_named_fields(headers: &HeaderMap) -> Vec<&str> {
    headers
        .get_all("connection")
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .map(str::trim)
        .collect()
}

/// Convert headers from reqwest Response to axum HeaderMap
/// Filters out hop-by-hop headers that shouldn't be forwarded
/// Retains Content-Encoding for unchanged encoded bytes. If reqwest decodes a
/// response, it removes the encoding header itself; rewriting callers must do
/// the same when they replace the body.
pub fn preserve_response_headers(reqwest_headers: &HeaderMap) -> HeaderMap {
    let mut headers = HeaderMap::new();

    // Connection can name additional hop-by-hop fields to remove.
    let connection_fields = connection_named_fields(reqwest_headers);

    for (name, value) in reqwest_headers.iter() {
        // Skip hop-by-hop headers that shouldn't be forwarded
        let name_str = name.as_str();
        if should_forward_response_header(name_str)
            && !connection_fields
                .iter()
                .any(|field| field.eq_ignore_ascii_case(name_str))
        {
            // The original name and value are already valid, so we can just clone them
            headers.append(name.clone(), value.clone());
        }
    }

    headers
}

/// Hop-by-hop fields, which belong to a single connection and must never be
/// relayed (RFC 9110 §7.6.1). `proxy-connection` is a non-standard but widely
/// sent alias of `connection`, so it is treated the same way.
fn is_hop_by_hop(name: &str) -> bool {
    matches!(
        name,
        "connection"
            | "proxy-connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "trailers"
            | "transfer-encoding"
            | "upgrade"
    )
}

/// Determine if a header should be forwarded from backend to client
fn should_forward_response_header(name: &str) -> bool {
    !is_hop_by_hop(name) && name != "host"
}

/// Determine if a header should be forwarded from client to backend
///
/// Unlike the response direction, `content-encoding` has to survive: the body
/// is relayed untouched, so the worker still needs it to read the body. `host`
/// is dropped so the worker sees the host of the URL the router actually
/// dialed rather than the router's own hostname.
fn should_forward_request_header(name: &str) -> bool {
    !is_hop_by_hop(name) && name != "host"
}

/// Propagate OpenTelemetry trace headers to a reqwest RequestBuilder
///
/// When OTel is enabled: actively injects the current span's trace context,
/// making the router's span the parent of the backend request's span.
/// When OTel is disabled: passively forwards existing trace headers from
/// the incoming request.
pub fn propagate_trace_headers(
    request: reqwest::RequestBuilder,
    headers: Option<&HeaderMap>,
) -> reqwest::RequestBuilder {
    crate::otel_http::propagate_trace_headers(request, headers)
}

/// Propagate specific headers from incoming request to outgoing reqwest RequestBuilder
///
/// This is a general-purpose helper for selectively forwarding headers by name.
/// Only headers whose names match the provided list (case-insensitive) are propagated.
///
/// # Arguments
/// * `request` - The reqwest RequestBuilder to add headers to
/// * `headers` - Optional incoming headers to check
/// * `header_names` - List of header names to propagate (matched case-insensitively)
///
/// # Returns
/// The RequestBuilder with matching headers added
pub fn propagate_headers(
    mut request: reqwest::RequestBuilder,
    headers: Option<&HeaderMap>,
    header_names: &[&str],
) -> reqwest::RequestBuilder {
    if let Some(h) = headers {
        // Only the allowlisted names are copied out, so checking those names
        // against the `Connection` list directly is enough and avoids
        // rebuilding the whole map for every outbound request.
        let connection_fields = connection_named_fields(h);
        for &name in header_names {
            if connection_fields
                .iter()
                .any(|field| field.eq_ignore_ascii_case(name))
            {
                continue;
            }
            for value in h.get_all(name) {
                request = request.header(name, value);
            }
        }
    }
    request
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn test_proxy_connection_is_not_forwarded() {
        let mut headers = HeaderMap::new();
        headers.insert("proxy-connection", "keep-alive".parse().unwrap());
        headers.insert("x-request-id", "abc".parse().unwrap());

        let request = sanitize_request_headers(&headers);
        assert!(request.get("proxy-connection").is_none());
        assert_eq!(request.get("x-request-id").unwrap(), "abc");

        let response = preserve_response_headers(&headers);
        assert!(response.get("proxy-connection").is_none());
        assert_eq!(response.get("x-request-id").unwrap(), "abc");
    }

    #[test]
    fn test_standard_trailer_header_is_not_forwarded() {
        let request = Request::builder()
            .header("trailer", "x-checksum")
            .header("x-public", "keep")
            .body(Body::empty())
            .unwrap();
        assert!(!copy_request_headers(&request)
            .iter()
            .any(|(name, _)| name == "trailer"));
        let response = preserve_response_headers(request.headers());
        assert!(!response.contains_key("trailer"));
        assert_eq!(response["x-public"], "keep");
    }

    #[test]
    fn test_preserve_repeated_set_cookie_headers() {
        let mut headers = HeaderMap::new();
        headers.append("set-cookie", "a=1; Path=/".parse().unwrap());
        headers.append("set-cookie", "b=2; Path=/".parse().unwrap());

        let result = preserve_response_headers(&headers);
        let cookies: Vec<_> = result
            .get_all("set-cookie")
            .iter()
            .map(|value| value.to_str().unwrap())
            .collect();

        assert_eq!(cookies, ["a=1; Path=/", "b=2; Path=/"]);
    }

    #[test]
    fn test_preserve_response_headers_skips_connection_named_fields() {
        let mut headers = HeaderMap::new();
        // Connection may be repeated, its value is a comma-separated list, and
        // the field names in it are case-insensitive and may be padded.
        headers.append("connection", "keep-alive, X-Backend-Hint".parse().unwrap());
        headers.append(
            "connection",
            " X-Internal-Trace ,x-Chain-Only".parse().unwrap(),
        );
        headers.insert("x-backend-hint", "backend-only".parse().unwrap());
        headers.insert("x-internal-trace", "private".parse().unwrap());
        headers.insert("x-chain-only", "chained".parse().unwrap());
        headers.insert("x-backend-hint-extra", "public".parse().unwrap());
        headers.insert("content-type", "application/json".parse().unwrap());

        let result = preserve_response_headers(&headers);

        assert!(result.get("connection").is_none());
        assert!(result.get("x-backend-hint").is_none());
        assert!(result.get("x-internal-trace").is_none());
        assert!(result.get("x-chain-only").is_none());
        // A name that only shares a prefix with a listed one must survive.
        assert_eq!(result["x-backend-hint-extra"], "public");
        assert_eq!(result["content-type"], "application/json");
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_preserve_response_headers_filters_hop_by_hop_headers() {
        let mut headers = HeaderMap::new();
        headers.insert("content-type", "application/json".parse().unwrap());
        headers.append("connection", "keep-alive".parse().unwrap());
        headers.append("connection", "close".parse().unwrap());
        headers.insert("transfer-encoding", "chunked".parse().unwrap());

        let result = preserve_response_headers(&headers);

        assert_eq!(result.len(), 1);
        assert_eq!(result["content-type"], "application/json");
    }

    #[test]
    fn test_to_policy_headers() {
        use axum::http::HeaderValue;

        assert!(to_policy_headers(None).is_none());

        let mut headers = HeaderMap::new();
        headers.insert("X-Session-ID", HeaderValue::from_static("abc"));
        headers.insert(
            "x-binary",
            HeaderValue::from_bytes(&[0xff, 0xfe]).expect("opaque header value"),
        );

        let converted = to_policy_headers(Some(&headers)).unwrap();
        assert_eq!(
            converted.get("x-session-id").map(String::as_str),
            Some("abc")
        );
        // Non-UTF8 values are skipped rather than failing the request.
        assert!(!converted.contains_key("x-binary"));
    }

    #[test]
    fn test_forwarded_request_headers_strip_hop_by_hop_and_connection_named_fields() {
        let mut headers = HeaderMap::new();
        // Connection may be repeated, its value is a comma-separated list, and
        // the field names in it are case-insensitive and may be padded.
        headers.append("connection", "keep-alive, X-Client-Hint".parse().unwrap());
        headers.append(
            "connection",
            " X-Internal-Trace ,x-Chain-Only".parse().unwrap(),
        );
        headers.insert("keep-alive", "timeout=5".parse().unwrap());
        headers.insert("transfer-encoding", "chunked".parse().unwrap());
        headers.insert("host", "router.local".parse().unwrap());
        headers.insert("x-client-hint", "internal".parse().unwrap());
        headers.insert("x-internal-trace", "trace-1".parse().unwrap());
        headers.insert("x-chain-only", "chained".parse().unwrap());
        headers.insert("x-client-hint-extra", "keep-me".parse().unwrap());
        headers.insert("content-type", "application/json".parse().unwrap());
        headers.insert("content-encoding", "gzip".parse().unwrap());
        headers.insert("authorization", "Bearer token".parse().unwrap());

        let forwarded = forwarded_request_headers(&headers);
        let names: Vec<&str> = forwarded.iter().map(|(name, _)| name.as_str()).collect();

        for dropped in [
            "connection",
            "keep-alive",
            "transfer-encoding",
            "host",
            "x-client-hint",
            "x-internal-trace",
            "x-chain-only",
        ] {
            assert!(
                !names.contains(&dropped),
                "{dropped} must not reach the worker, got {names:?}"
            );
        }
        // A name that only shares a prefix with a listed one must survive.
        assert!(names.contains(&"x-client-hint-extra"));
        // End-to-end fields survive. content-encoding especially: the body is
        // relayed as-is, so the worker still needs it to read the body.
        assert!(names.contains(&"content-type"));
        assert!(names.contains(&"content-encoding"));
        assert!(names.contains(&"authorization"));
        assert_eq!(forwarded.len(), 4);
        assert_eq!(
            forwarded
                .iter()
                .find(|(name, _)| name == "authorization")
                .map(|(_, value)| value.as_str()),
            Some("Bearer token")
        );
    }

    #[test]
    fn test_apply_forwarded_request_headers_owns_auth_rank_identity_and_reencoded_headers() {
        let mut headers = HeaderMap::new();
        headers.insert("authorization", "Bearer client-key".parse().unwrap());
        headers.insert("x-data-parallel-rank", "0".parse().unwrap());
        headers.insert("accept-encoding", "gzip, br".parse().unwrap());
        headers.insert("content-encoding", "gzip".parse().unwrap());
        headers.insert("content-digest", "sha-256=stale".parse().unwrap());
        headers.insert("x-request-id", "client-id".parse().unwrap());
        headers.insert("anthropic-version", "2023-06-01".parse().unwrap());
        headers.insert("x-custom", "kept".parse().unwrap());

        let request = apply_forwarded_request_headers(
            reqwest::Client::new().post("https://worker.invalid/v1/messages"),
            Some(&headers),
            ForwardedRequestHeaders {
                api_key: Some("router-key"),
                dp_rank: Some(1),
                identity_encoding: true,
                body_reencoded: true,
                router_owned: &["x-request-id"],
            },
        )
        .build()
        .unwrap();
        let sent = request.headers();

        assert_eq!(sent.get_all("authorization").iter().count(), 1);
        assert_eq!(sent["authorization"], "Bearer router-key");
        assert_eq!(sent.get_all("x-data-parallel-rank").iter().count(), 1);
        assert_eq!(sent["x-data-parallel-rank"], "1");
        assert_eq!(sent.get_all("accept-encoding").iter().count(), 1);
        assert_eq!(sent["accept-encoding"], "identity");
        assert_eq!(sent["anthropic-version"], "2023-06-01");
        assert_eq!(sent["x-custom"], "kept");
        for dropped in ["content-encoding", "content-digest", "x-request-id", "host"] {
            assert!(
                !sent.contains_key(dropped),
                "{dropped} must not be forwarded"
            );
        }
    }
}
