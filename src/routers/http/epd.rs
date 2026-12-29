//! EPD encoder stage: encodes a request's media on the encoder pool before
//! P or PD runs it. The steps that do not depend on the worker transport
//! live here, and both transports run them: which encoder encodes which
//! item (`assign`), the request id, the Mooncake consumer lookup and its
//! `EcTransferGuard`, the fan-out, and the EC transfer entries. `http`
//! rewrites the OpenAI body into `*_embeds` parts; `grpc` locates each
//! item's marker in PD's token prompt, and `backend::encoder` owns the gRPC
//! worker messages.

use crate::backend::frontend::{GrpcMedia, PreparedRequest};
use crate::config::EpdConfig;
use crate::protocols::media::MediaModality;
use axum::http::{HeaderMap, StatusCode};
use futures_util::stream::{FuturesUnordered, StreamExt};
use serde_json::{json, Map, Value};
use std::collections::HashSet;
use std::future::Future;
use std::time::{Duration, Instant};
use uuid::Uuid;

mod assign;
mod grpc;
mod http;

use assign::{EncoderGroup, EncoderPolicy, RoundRobin};
pub(super) use grpc::EncoderStageFailure;

type EpdError = (StatusCode, String);

#[derive(Debug)]
pub(super) struct EncoderStage {
    config: EpdConfig,
    policy: Box<dyn EncoderPolicy>,
}

/// Cancel abandoned Mooncake pushes when preparation or the P/PD request ends early.
pub(super) struct EcTransferGuard {
    control_addr: String,
    transfer_ids: Vec<String>,
}

impl EcTransferGuard {
    fn retain(&mut self, transfer_ids: Vec<String>) {
        let mut abandoned = Self {
            control_addr: self.control_addr.clone(),
            transfer_ids: std::mem::replace(&mut self.transfer_ids, transfer_ids),
        };
        abandoned
            .transfer_ids
            .retain(|id| !self.transfer_ids.contains(id));
    }

    pub(super) fn disarm(&mut self) {
        self.transfer_ids.clear();
    }
}

impl Drop for EcTransferGuard {
    fn drop(&mut self) {
        if self.transfer_ids.is_empty() {
            return;
        }
        let transfer_ids = std::mem::take(&mut self.transfer_ids);
        let control_addr = self.control_addr.clone();
        // No blocking ZMQ operations on the HTTP runtime threads.
        tokio::task::spawn_blocking(move || {
            if let Err(error) = cancel_ec_transfers(&control_addr, &transfer_ids) {
                tracing::warn!(%error, %control_addr, "Could not discover EC consumer shards for cancellation");
            }
        });
    }
}

fn ec_control_request(
    context: &zmq::Context,
    address: &str,
    request: &Value,
) -> anyhow::Result<Value> {
    let socket = context.socket(zmq::REQ)?;
    socket.set_linger(0)?;
    socket.set_sndtimeo(1000)?;
    socket.set_rcvtimeo(1000)?;
    socket.connect(address)?;
    socket.send(serde_json::to_vec(request)?.as_slice(), 0)?;
    let mut response: Value = serde_json::from_slice(&socket.recv_bytes(0)?)?;
    anyhow::ensure!(
        response["ok"] == true,
        "EC control request failed: {}",
        response["error"]
    );
    Ok(response["result"].take())
}

fn cancel_ec_transfers(control_addr: &str, transfer_ids: &[String]) -> anyhow::Result<()> {
    let context = zmq::Context::new();
    let peers = ec_control_request(&context, control_addr, &json!({"op": "peers"}))?;
    let ports: Vec<u16> = serde_json::from_value(peers["ports"].clone())?;
    anyhow::ensure!(
        !ports.is_empty() && !ports.contains(&0),
        "Invalid EC consumer shard ports"
    );
    let (prefix, _) = control_addr
        .rsplit_once(':')
        .ok_or_else(|| anyhow::anyhow!("Invalid EC control address: {control_addr}"))?;
    for port in ports {
        let address = format!("{prefix}:{port}");
        for transfer_id in transfer_ids {
            let request = json!({"op": "cancel", "transfer_id": transfer_id, "abandon": true});
            if let Err(error) = ec_control_request(&context, &address, &request) {
                tracing::warn!(%error, %address, %transfer_id, "Could not cancel abandoned EC transfer");
            }
        }
    }
    Ok(())
}

impl EncoderStage {
    pub(super) fn validate_consumers<'a>(
        config: &EpdConfig,
        urls: impl Iterator<Item = &'a str>,
    ) -> Result<(), String> {
        if config.consumer_zmq_addrs.is_empty() {
            return Ok(());
        }
        let urls: HashSet<_> = urls.collect();
        if let Some(url) = urls
            .iter()
            .filter(|url| !config.consumer_zmq_addrs.contains_key(**url))
            .min()
        {
            return Err(format!(
                "EPD consumer_zmq_addrs is missing resolved consumer URL: {url}"
            ));
        }
        if urls.is_empty() || config.consumer_zmq_addrs.len() != urls.len() {
            return Err("EPD consumer_zmq_addrs must map every resolved embedding consumer URL exactly once".into());
        }
        Ok(())
    }

    pub(super) fn new(config: EpdConfig) -> Self {
        Self {
            config,
            policy: Box::new(RoundRobin::default()),
        }
    }

    /// gRPC EPD needs `PromptInfo.media`. HTTP EPD does not use that handoff.
    pub(super) fn uses_grpc_handoff(&self) -> bool {
        self.config.is_grpc()
    }

    /// See [`EpdConfig::worker_error`]; this router's workers are combined PD.
    pub(super) fn worker_error(&self, url: &str, dp_size: usize) -> Option<String> {
        self.config.worker_error(url, true, dp_size)
    }

    /// Whether the encoder stage must wait for the consumer to be selected:
    /// Mooncake producers push to the consumer's address.
    pub(super) fn encodes_after_selection(&self) -> bool {
        !self.config.consumer_zmq_addrs.is_empty()
    }

    /// Wait for at least one healthy gRPC encoder, then check all encoders
    /// and consumers for prompt media support.
    pub(super) async fn refuse_without_prompt_media(
        config: &EpdConfig,
        consumer_urls: &[String],
        worker_startup_timeout_secs: u64,
        worker_startup_check_interval_secs: u64,
        health_endpoint: &str,
        auth: &crate::backend::WorkerAuth,
    ) -> Result<(), String> {
        if !config.is_grpc() {
            return Ok(());
        }
        let deadline = Instant::now() + Duration::from_secs(worker_startup_timeout_secs);
        crate::routers::http::router::Router::wait_for_healthy_workers_with_auth(
            &config.encoder_urls,
            worker_startup_timeout_secs,
            worker_startup_check_interval_secs,
            health_endpoint,
            |url| auth.key_for(url),
        )
        .await?;
        let urls: Vec<&str> = config
            .encoder_urls
            .iter()
            .chain(consumer_urls.iter())
            .map(String::as_str)
            .collect();
        loop {
            match crate::backend::control::refuse_grpc_epd_without_prompt_media(
                urls.iter().copied(),
                auth,
            )
            .await
            {
                Ok(()) => return Ok(()),
                Err(error) if error.contains("could not read the engine version") => {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        return Err(error);
                    }
                    let pause = Duration::from_secs(worker_startup_check_interval_secs)
                        .max(Duration::from_millis(50))
                        .min(remaining);
                    tokio::time::sleep(pause).await;
                }
                Err(error) => return Err(error),
            }
        }
    }
}

impl EncoderStage {
    /// The encoder calls for items of these modalities, in request order.
    fn assign(&self, modalities: &[MediaModality]) -> Vec<EncoderGroup> {
        self.policy
            .assign(modalities, self.config.encoder_urls.len())
    }

    /// Under Mooncake, the selected consumer's control address, held by the
    /// guard that cancels `transfer_ids` if the request is abandoned. `None`
    /// without Mooncake.
    fn consumer_transfers<'a>(
        &self,
        consumer_url: &str,
        transfer_ids: impl Iterator<Item = &'a str>,
    ) -> Result<Option<EcTransferGuard>, EpdError> {
        if self.config.consumer_zmq_addrs.is_empty() {
            return Ok(None);
        }
        let control_addr = self
            .config
            .consumer_zmq_addrs
            .get(consumer_url)
            .ok_or_else(|| {
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Selected embedding consumer has no EC control address".to_string(),
                )
            })?;
        Ok(Some(EcTransferGuard {
            control_addr: control_addr.clone(),
            transfer_ids: transfer_ids.map(str::to_owned).collect(),
        }))
    }

    /// Run `call` for every group on its encoder, concurrently, and return
    /// the replies in group order. `check` sees each reply as it completes.
    /// An error from either ends the stage at once and drops the calls still
    /// running, which aborts them; `EcTransferGuard` still cancels transfers
    /// that were already published.
    ///
    /// `try_join_all` does not do this for every fan-out. futures-util 0.3
    /// fail-fasts only while the iterator's upper bound is 30 or less. Past
    /// that it collects through `FuturesOrdered`, which holds a later error
    /// until every earlier group finishes. Audio and video are one group
    /// each, so 31 items take that path.
    async fn fan_out<'a, R, F, Fut>(
        &'a self,
        groups: &'a [EncoderGroup],
        call: F,
        mut check: impl FnMut(&EncoderGroup, &R) -> Result<(), EpdError>,
    ) -> Result<Vec<R>, EpdError>
    where
        F: Fn(&'a EncoderGroup, &'a str) -> Fut,
        Fut: Future<Output = Result<R, EpdError>>,
    {
        let mut inflight: FuturesUnordered<_> = groups
            .iter()
            .enumerate()
            .map(|(index, group)| {
                let reply = call(group, &self.config.encoder_urls[group.encoder]);
                async move { reply.await.map(|reply| (index, reply)) }
            })
            .collect();
        let mut replies: Vec<Option<R>> = groups.iter().map(|_| None).collect();
        while let Some(reply) = inflight.next().await {
            let (index, reply) = reply?;
            check(&groups[index], &reply)?;
            replies[index] = Some(reply);
        }
        replies.into_iter().collect::<Option<Vec<_>>>().ok_or((
            StatusCode::INTERNAL_SERVER_ERROR,
            "Encoder fan-out lost a completed group".into(),
        ))
    }
}

/// The client's `x-request-id`, else a fresh one.
fn stage_request_id(headers: Option<&HeaderMap>) -> String {
    headers
        .and_then(|h| h.get("x-request-id"))
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned)
        .unwrap_or_else(|| Uuid::new_v4().to_string())
}

/// One encoder call's request id: unique per call even when a request's
/// calls share an encoder.
fn encoder_request_id(request_id: &str, first_item: usize, transfer_id: &str) -> String {
    format!("{request_id}:{first_item}:{transfer_id:.6}")
}

fn new_transfer_id() -> String {
    Uuid::new_v4().simple().to_string()
}

/// An encoder call's `ec_transfer_params`: push these transfers to the
/// consumer at `control_addr`.
fn push_params<'a>(
    control_addr: &str,
    transfer_ids: impl Iterator<Item = &'a str>,
) -> Map<String, Value> {
    let mut params = Map::new();
    params.insert("consumer_zmq".into(), json!(control_addr));
    params.insert(
        "ec_items".into(),
        transfer_ids
            .map(|transfer_id| json!({ "transfer_id": transfer_id }))
            .collect(),
    );
    params
}

/// The consumer's `ec_items` entry for one encoded item.
fn ec_item(mm_hash: &str, transfer_id: &str) -> Value {
    json!({"mm_hash": mm_hash, "transfer_id": transfer_id})
}

/// The EPD side of a gRPC two-stage P/D dispatch: the pending EC transfers,
/// and the media P hands to D.
#[derive(Default)]
pub(super) struct EpdHandoff {
    transfers: Option<EcTransferGuard>,
}

impl EpdHandoff {
    pub(super) fn new(transfers: Option<EcTransferGuard>) -> Self {
        Self { transfers }
    }

    /// D can start beside P only when it does not need the features P
    /// returns for raw media.
    pub(super) fn allows_concurrent_decode(prepared: &PreparedRequest) -> bool {
        !prepared.needs_prefill_media()
    }

    /// P answered, so it consumed the pushed embeddings.
    pub(super) fn prefill_done(&mut self) {
        if let Some(transfers) = self.transfers.as_mut() {
            transfers.disarm();
        }
    }

    /// [`Self::prefill_done`]; when P took raw media, D gets the features
    /// and expanded prompt P returned instead.
    pub(super) fn after_prefill(
        &mut self,
        media: Option<GrpcMedia>,
        prepared: &mut PreparedRequest,
    ) {
        self.prefill_done();
        if let Some(media) = media {
            prepared.set_media(media);
        }
    }

    /// D's request: the prompt layout and KV, not P's encoder-cache
    /// reservations.
    pub(super) fn decode_request(prepared: PreparedRequest) -> PreparedRequest {
        prepared.for_decode()
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    fn stage(encoders: usize, consumers: &[(&str, &str)]) -> EncoderStage {
        EncoderStage::new(EpdConfig {
            encoder_urls: (0..encoders).map(|i| format!("http://e{i}")).collect(),
            consumer_zmq_addrs: consumers
                .iter()
                .map(|(url, addr)| (url.to_string(), addr.to_string()))
                .collect(),
        })
    }

    #[test]
    fn consumer_lookup_is_mooncake_only() {
        let ids = ["a", "b"];
        assert!(stage(1, &[])
            .consumer_transfers("pd", ids.into_iter())
            .unwrap()
            .is_none());
        let mooncake = stage(1, &[("pd@0", "tcp://p:5000")]);
        let mut guard = mooncake
            .consumer_transfers("pd@0", ids.into_iter())
            .unwrap()
            .unwrap();
        assert_eq!(guard.control_addr, "tcp://p:5000");
        assert_eq!(guard.transfer_ids, ["a", "b"]);
        guard.disarm();
        let error = mooncake
            .consumer_transfers("pd", ids.into_iter())
            .err()
            .unwrap();
        assert_eq!(error.0, StatusCode::SERVICE_UNAVAILABLE);
    }

    #[test]
    fn encoder_payloads_share_one_shape() {
        assert_eq!(encoder_request_id("req", 2, "abcdef0123"), "req:2:abcdef");
        assert_eq!(
            Value::Object(push_params("tcp://p:5000", ["t1", "t2"].into_iter())),
            json!({"consumer_zmq": "tcp://p:5000", "ec_items": [
                {"transfer_id": "t1"}, {"transfer_id": "t2"}
            ]})
        );
        assert_eq!(
            ec_item("h", "t1"),
            json!({"mm_hash": "h", "transfer_id": "t1"})
        );
        let mut headers = HeaderMap::new();
        headers.insert("x-request-id", "client".parse().unwrap());
        assert_eq!(stage_request_id(Some(&headers)), "client");
        assert_ne!(stage_request_id(None), stage_request_id(None));
    }

    #[tokio::test]
    async fn fan_out_keeps_group_order_and_fails_fast() {
        let stage = stage(2, &[]);
        let groups = stage.assign(&[MediaModality::Audio, MediaModality::Video]);
        // The second group finishes first; replies still come back in group order.
        let replies = stage
            .fan_out(
                &groups,
                |group, url| async move {
                    if group.items[0] == 0 {
                        tokio::time::sleep(Duration::from_millis(20)).await;
                    }
                    Ok::<_, EpdError>(format!("{url}:{}", group.items[0]))
                },
                |_, _| Ok(()),
            )
            .await
            .unwrap();
        assert_eq!(replies, ["http://e0:0", "http://e1:1"]);

        // A rejected reply drops the stalled sibling instead of waiting for it.
        let polled = AtomicUsize::new(0);
        let started = std::time::Instant::now();
        let error = stage
            .fan_out(
                &groups,
                |group, _| {
                    let polled = &polled;
                    async move {
                        polled.fetch_add(1, Ordering::SeqCst);
                        if group.items[0] == 0 {
                            tokio::time::sleep(Duration::from_secs(30)).await;
                        }
                        Ok::<_, EpdError>(group.items[0])
                    }
                },
                |_, reply| match reply {
                    1 => Err((StatusCode::BAD_REQUEST, "rejected".into())),
                    _ => Ok(()),
                },
            )
            .await
            .unwrap_err();
        assert_eq!(error.0, StatusCode::BAD_REQUEST);
        assert_eq!(polled.load(Ordering::SeqCst), 2);
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn control_request_rejects_remote_errors() {
        let context = zmq::Context::new();
        let socket = context.socket(zmq::REP).unwrap();
        socket.set_rcvtimeo(5000).unwrap();
        socket.set_sndtimeo(5000).unwrap();
        socket.set_linger(0).unwrap();
        socket.bind("tcp://127.0.0.1:*").unwrap();
        let address = socket.get_last_endpoint().unwrap().unwrap();
        let server = std::thread::spawn(move || {
            socket.recv_bytes(0).unwrap();
            socket
                .send(
                    b"{\"ok\":false,\"error\":\"injected failure\"}".as_slice(),
                    0,
                )
                .unwrap();
        });
        let result = ec_control_request(&context, &address, &json!({"op": "peers"}));
        server.join().unwrap();
        assert!(result.unwrap_err().to_string().contains("injected failure"));
    }
}
