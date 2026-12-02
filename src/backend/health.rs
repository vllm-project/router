//! `grpc.health.v1` Check on the worker `--grpc-port`.
//!
//! Empty service name = overall server status (`vllm-rs` publishes that
//! from engine health). Not `Control.GetServerInfo` and not HTTP `/health`.

use std::time::Duration;

use tonic::transport::Channel;
use tonic_health::pb::health_check_response::ServingStatus;
use tonic_health::pb::health_client::HealthClient;
use tonic_health::pb::HealthCheckRequest;
use url::{Position, Url};

use super::detect::grpc_connect_uri;

/// Keep only the scheme, host, port and path in health diagnostics.
pub(crate) fn health_diagnostic_target(raw_url: &str) -> String {
    match Url::parse(raw_url) {
        Ok(url) if url.has_host() => format!(
            "{}://{}",
            url.scheme(),
            &url[Position::BeforeHost..Position::AfterPath]
        ),
        _ => "<invalid worker URL>".to_owned(),
    }
}

/// `Ok(())` when `grpc.health.v1` reports `SERVING`.
pub async fn check_grpc_health(worker_url: &str, timeout: Duration) -> Result<(), String> {
    let uri = grpc_connect_uri(worker_url)?;
    let target = || health_diagnostic_target(&uri);
    let channel = Channel::from_shared(uri.clone())
        .map_err(|e| format!("invalid grpc uri {}: {e}", target()))?
        .connect_timeout(timeout)
        .timeout(timeout)
        .connect()
        .await
        .map_err(|e| format!("grpc health connect {}: {e}", target()))?;
    let mut client = HealthClient::new(channel);
    let resp = tokio::time::timeout(
        timeout,
        client.check(HealthCheckRequest {
            service: String::new(),
        }),
    )
    .await
    .map_err(|_| format!("grpc health check timeout {}", target()))?
    .map_err(|e| format!("grpc health check {}: {e}", target()))?;
    match ServingStatus::try_from(resp.into_inner().status) {
        Ok(ServingStatus::Serving) => Ok(()),
        Ok(other) => Err(format!("grpc health {}: {other:?}", target())),
        Err(_) => Err(format!("grpc health {}: unknown status", target())),
    }
}

/// `check_grpc_health` with `limit` on the probe as a whole: on its own it
/// applies the limit to the connect and again to the check. No test covers
/// this, since exceeding `limit` takes a slow TCP connect.
pub(crate) async fn check_grpc_health_within(
    worker_url: &str,
    limit: Duration,
) -> Result<(), String> {
    tokio::time::timeout(limit, check_grpc_health(worker_url, limit))
        .await
        .unwrap_or_else(|_| {
            Err(format!(
                "grpc health check timed out: {}",
                health_diagnostic_target(worker_url)
            ))
        })
}
