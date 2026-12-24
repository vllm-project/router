use crate::config::EpdConfig;
use axum::http::{HeaderMap, StatusCode};
use futures_util::stream::{FuturesUnordered, StreamExt};
use reqwest::{Client, RequestBuilder};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use uuid::Uuid;

mod grpc;
pub(super) use grpc::EncoderStageFailure;

type EpdError = (StatusCode, String);

struct MediaItem {
    message_index: usize,
    content_index: usize,
    kind: &'static str,
    content_id: String,
    transfer_id: String,
    media: Value,
}

#[derive(Debug)]
pub(super) struct EncoderStage {
    config: EpdConfig,
    next_encoder: AtomicUsize,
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
            next_encoder: AtomicUsize::new(0),
        }
    }

    pub(super) fn uses_grpc_handoff(&self) -> bool {
        Self::grpc_handoff(&self.config)
    }

    /// gRPC EPD needs `PromptInfo.media`. HTTP EPD does not use that handoff.
    pub(super) fn grpc_handoff(config: &EpdConfig) -> bool {
        !config.encoder_urls.is_empty()
            && config
                .encoder_urls
                .iter()
                .all(|url| crate::backend::is_grpc_url(url))
    }

    /// Wait until each gRPC encoder answers health, then refuse a worker that
    /// cannot return `PromptInfo.media` or accept `ResponseOptions.prompt_media`.
    pub(super) async fn refuse_without_prompt_media(
        config: &EpdConfig,
        consumer_urls: &[String],
        worker_startup_timeout_secs: u64,
        worker_startup_check_interval_secs: u64,
        auth: &crate::backend::WorkerAuth,
    ) -> Result<(), String> {
        if !Self::grpc_handoff(config) {
            return Ok(());
        }
        crate::routers::http::router::Router::wait_for_healthy_workers_with_auth(
            &config.encoder_urls,
            worker_startup_timeout_secs,
            worker_startup_check_interval_secs,
            |url| auth.key_for(url),
        )
        .await?;
        let urls = config
            .encoder_urls
            .iter()
            .chain(consumer_urls.iter())
            .map(String::as_str);
        crate::backend::control::refuse_grpc_epd_without_prompt_media(urls, auth).await
    }

    pub(super) async fn prepare(
        &self,
        client: &Client,
        mut body: Value,
        consumer_url: &str,
        headers: Option<&HeaderMap>,
        api_key: Option<&str>,
    ) -> Result<(Value, Option<EcTransferGuard>), EpdError> {
        let started = Instant::now();
        if !self.config.consumer_zmq_addrs.is_empty()
            && super::dp_utils::extract_dp_rank(consumer_url).is_ok()
            && body
                .get("ec_transfer_params")
                .and_then(Value::as_object)
                .is_some_and(|params| !params.is_empty())
        {
            return Err((
                StatusCode::BAD_REQUEST,
                "Mooncake DP routing cannot reuse caller-provided EC handles; send raw media instead".into(),
            ));
        }
        let items = collect_media_items(&body)?;
        if items.is_empty() {
            return Ok((body, None));
        }
        let mut embed_positions = Vec::new();
        for (message_index, message) in body["messages"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            for (content_index, item) in message
                .get("content")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .enumerate()
            {
                if matches!(
                    item.get("type").and_then(Value::as_str),
                    Some("image_embeds" | "audio_embeds" | "video_embeds")
                ) {
                    embed_positions.push((message_index, content_index));
                }
            }
        }
        let consumer_addr = self.config.consumer_zmq_addrs.get(consumer_url);
        if !self.config.consumer_zmq_addrs.is_empty() && consumer_addr.is_none() {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                "Selected embedding consumer has no EC control address".into(),
            ));
        }
        let mut pending = consumer_addr.map(|control_addr| EcTransferGuard {
            control_addr: control_addr.clone(),
            transfer_ids: items.iter().map(|item| item.transfer_id.clone()).collect(),
        });
        let request_id = headers
            .and_then(|h| h.get("x-request-id"))
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned)
            .unwrap_or_else(|| Uuid::new_v4().to_string());
        let start = self.next_encoder.fetch_add(items.len(), Ordering::Relaxed);
        // Round-robin per item, then batch the images of one request that land
        // on the same encoder into a single call, like the Python EPD proxy.
        // Audio and video items stay singleton groups.
        let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut image_group_of: HashMap<usize, usize> = HashMap::new();
        for (index, item) in items.iter().enumerate() {
            let encoder = start.wrapping_add(index) % self.config.encoder_urls.len();
            if item.kind == "image_url" {
                match image_group_of.get(&encoder) {
                    Some(&group) => groups[group].1.push(index),
                    None => {
                        image_group_of.insert(encoder, groups.len());
                        groups.push((encoder, vec![index]));
                    }
                }
            } else {
                groups.push((encoder, vec![index]));
            }
        }
        // A failed encoder must not leave the other calls running. Dropping
        // those futures aborts their HTTP requests. `EcTransferGuard` still
        // cancels transfers that were already published when this returns.
        //
        // `try_join_all` does not do this for every fan-out. futures-util 0.3
        // fail-fasts only while the iterator's upper bound is 30 or less. Past
        // that it collects through `FuturesOrdered`, which holds a later error
        // until every earlier group finishes. Audio and video are one group
        // each, so 31 items take that path. Completion order returns the first
        // error and drops the rest. Replies are written back by group index so
        // a successful fan-out stays in the order the zip below expects.
        let consumer_addr = consumer_addr.map(String::as_str);
        let mut inflight = FuturesUnordered::new();
        for (group_index, (encoder, indices)) in groups.iter().enumerate() {
            let encoder_url = &self.config.encoder_urls[*encoder];
            let mut request = client
                .post(format!(
                    "{}/v1/chat/completions",
                    encoder_url.trim_end_matches('/')
                ))
                .header(
                    "x-request-id",
                    format!(
                        "{request_id}:{}:{:.6}",
                        indices[0], items[indices[0]].transfer_id
                    ),
                );
            if let Some(key) = api_key {
                request = request.bearer_auth(key);
            } else if let Some(auth) = headers.and_then(|h| h.get("authorization")) {
                request = request.header("authorization", auth);
            }
            let items = &items;
            let body = &body;
            inflight.push(async move {
                encode_group(request, items, indices, body, consumer_addr)
                    .await
                    .map(|reply| (group_index, reply))
            });
        }
        let mut replies = vec![None; groups.len()];
        while let Some(item) = inflight.next().await {
            let (group_index, reply) = item?;
            // A 2xx body can already be unusable. Reject it before the other
            // groups finish, so a blocked sibling is dropped instead of
            // holding the request open. Metadata is checked only for the
            // entry this group would actually apply.
            let indices = &groups[group_index].1;
            reject_unusable_item_indices(indices, &reply)?;
            reject_unusable_matched_metadata(indices, &items, &reply)?;
            replies[group_index] = Some(reply);
        }
        // The queue is already empty, so this does not cancel anything. It ends
        // the futures' borrow of `body` before the rewrite below mutates it.
        drop(inflight);
        let replies = replies.into_iter().collect::<Option<Vec<_>>>().ok_or((
            StatusCode::INTERNAL_SERVER_ERROR,
            "Encoder fan-out lost a completed group".into(),
        ))?;
        let mut handles = Map::new();
        // Sort transfers by content position, including caller-supplied embeds.
        let mut transfers = Vec::new();
        let mut used_transfer_ids = Vec::new();
        let mut rewritten = 0;
        for ((_, indices), mut reply) in groups.iter().zip(replies) {
            let Some(Value::Object(params)) = reply.get_mut("ec_transfer_params").map(Value::take)
            else {
                // No EC report at all: keep the raw media but pin its uuid so
                // the consumer derives the same mm_hash the encoder used.
                for &index in indices {
                    let item = &items[index];
                    body["messages"][item.message_index]["content"][item.content_index] =
                        item.media.clone();
                }
                continue;
            };
            // Position is the reliable correlation when the engine rehashes
            // uuids with processing options; the uuid key and the single-entry
            // shape are fallbacks for encoders without position metadata.
            // `reject_unusable_item_indices` already returned 502 for a
            // duplicate or out-of-range index, before the other groups finished.
            for (local, &index) in indices.iter().enumerate() {
                let item = &items[index];
                let entry = matched_encoder_report(indices, local, &item.content_id, &params)
                    .map(|(hash, reported)| (hash.clone(), reported.clone()));
                let Some((hash, reported)) = entry else {
                    // Unreported item (e.g. an encoder-side processor cache
                    // hit): keep the raw media with its uuid pinned.
                    body["messages"][item.message_index]["content"][item.content_index] =
                        item.media.clone();
                    continue;
                };
                if let Some(metadata) = reported
                    .get("metadata")
                    .and_then(Value::as_object)
                    .filter(|m| !m.is_empty())
                {
                    let metadata = flatten_metadata(metadata)?;
                    let kind = match item.kind {
                        "image_url" => "image_embeds",
                        "video_url" => "video_embeds",
                        _ => "audio_embeds",
                    };
                    body["messages"][item.message_index]["content"][item.content_index] = json!({
                        "type": kind,
                        (kind): metadata,
                        "uuid": item.content_id,
                    });
                    transfers.push((
                        (item.message_index, item.content_index),
                        json!({
                            "mm_hash": hash,
                            "transfer_id": item.transfer_id,
                        }),
                    ));
                    used_transfer_ids.push(item.transfer_id.clone());
                    rewritten += 1;
                } else {
                    // The encoder reported no placeholder metadata (e.g. a
                    // processor cache hit): keep the raw media with its uuid
                    // pinned and hand the transfer to the consumer, which can
                    // then reuse the published embedding after re-preprocessing
                    // instead of abandoning the transfer.
                    body["messages"][item.message_index]["content"][item.content_index] =
                        item.media.clone();
                    transfers.push((
                        (item.message_index, item.content_index),
                        json!({
                            "mm_hash": hash,
                            "transfer_id": item.transfer_id,
                        }),
                    ));
                    used_transfer_ids.push(item.transfer_id.clone());
                }
                handles.insert(hash, reported);
            }
        }
        if !handles.is_empty() {
            let mut previous = Vec::new();
            if let Some(Value::Object(mut existing)) =
                body.get_mut("ec_transfer_params").map(Value::take)
            {
                if let Some(Value::Array(entries)) = existing.remove("ec_items") {
                    previous = entries;
                }
                existing.extend(handles);
                handles = existing;
            }
            if previous.len() == embed_positions.len() {
                transfers.extend(embed_positions.into_iter().zip(previous.drain(..)));
            }
            transfers.sort_by_key(|(position, _)| *position);
            previous.extend(transfers.into_iter().map(|(_, entry)| entry));
            if !previous.is_empty() {
                handles.insert("ec_items".into(), Value::Array(previous));
            }
            body["ec_transfer_params"] = Value::Object(handles);
        }
        if let Some(pending) = pending.as_mut() {
            pending.retain(used_transfer_ids);
        }
        tracing::info!(
            %request_id,
            items = items.len(),
            rewritten,
            encode_ms = started.elapsed().as_secs_f64() * 1000.0,
            "EPD encoder stage complete"
        );
        Ok((body, pending))
    }
}

fn collect_media_items(body: &Value) -> Result<Vec<MediaItem>, EpdError> {
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| (StatusCode::BAD_REQUEST, "messages must be an array".into()))?;
    let mut items = Vec::new();
    for (message_index, message) in messages.iter().enumerate() {
        let Some(content) = message.get("content").and_then(Value::as_array) else {
            continue;
        };
        for (content_index, item) in content.iter().enumerate() {
            let kind = match item.get("type").and_then(Value::as_str) {
                Some("image_url") => "image_url",
                Some("video_url") => "video_url",
                Some("audio_url") => "audio_url",
                _ => continue,
            };
            let url = item[kind]["url"]
                .as_str()
                .filter(|v| !v.is_empty())
                .ok_or_else(|| {
                    (
                        StatusCode::BAD_REQUEST,
                        format!("{kind}.url must be a nonempty string"),
                    )
                })?;
            // A caller-supplied uuid wins (matches the reference EPD proxy):
            // it pins the EC cache identity, e.g. for retrying against an
            // already published embedding. Hash the URL only as a fallback.
            let content_id = item
                .get("uuid")
                .and_then(Value::as_str)
                .filter(|v| !v.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("{:x}", Sha256::digest(url.as_bytes())));
            let transfer_id = Uuid::new_v4().simple().to_string();
            let mut media = item.clone();
            media["uuid"] = json!(content_id);
            items.push(MediaItem {
                message_index,
                content_index,
                kind,
                content_id,
                transfer_id,
                media,
            });
        }
    }
    Ok(items)
}

async fn encode_group(
    request: RequestBuilder,
    items: &[MediaItem],
    indices: &[usize],
    body: &Value,
    consumer_addr: Option<&str>,
) -> Result<Value, EpdError> {
    let mut payload = json!({
        "model": body.get("model"),
        "stream": false,
        "messages": [{
            "role": "user",
            "content": indices.iter().map(|&i| items[i].media.clone()).collect::<Vec<_>>(),
        }],
    });
    // Per-request preprocessing options must agree on both sides.
    for key in [
        "mm_processor_kwargs",
        "media_io_kwargs",
        "priority",
        "session_id",
    ] {
        if let Some(value) = body.get(key) {
            payload[key] = value.clone();
        }
    }
    if let Some(control_addr) = consumer_addr {
        payload["ec_transfer_params"] = json!({
            "consumer_zmq": control_addr,
            "ec_items": indices
                .iter()
                .map(|&i| json!({"transfer_id": items[i].transfer_id}))
                .collect::<Vec<_>>(),
        });
    }
    let request = request.json(&payload);
    drop(payload);
    let response = crate::otel_http::send_request(request).await.map_err(|e| {
        (
            StatusCode::BAD_GATEWAY,
            format!("Encoder request failed: {e}"),
        )
    })?;
    if !response.status().is_success() {
        return Err((response.status(), "Encoder request failed".into()));
    }
    response.json::<Value>().await.map_err(|e| {
        (
            StatusCode::BAD_GATEWAY,
            format!("Invalid encoder response: {e}"),
        )
    })
}

/// The report this group would apply for `local`, or none when the item
/// stays on its raw media. An extra params entry that does not match is left
/// unused and must not fail the request.
fn matched_encoder_report<'a>(
    indices: &[usize],
    local: usize,
    content_id: &str,
    params: &'a Map<String, Value>,
) -> Option<(&'a String, &'a Value)> {
    if indices.len() > 1 {
        for (mm_hash, reported) in params.iter() {
            let Some(item_indices) = reported.get("item_indices").and_then(Value::as_array) else {
                continue;
            };
            let matches_local = item_indices
                .iter()
                .any(|value| value.as_u64() == Some(local as u64));
            if matches_local {
                return Some((mm_hash, reported));
            }
        }
    }
    if let Some((hash, reported)) = params.get_key_value(content_id) {
        return Some((hash, reported));
    }
    if indices.len() == 1 && params.len() == 1 {
        return params.iter().next();
    }
    None
}

fn reject_unusable_matched_metadata(
    indices: &[usize],
    items: &[MediaItem],
    reply: &Value,
) -> Result<(), EpdError> {
    let Some(params) = reply.get("ec_transfer_params").and_then(Value::as_object) else {
        return Ok(());
    };
    for (local, &index) in indices.iter().enumerate() {
        let Some((_, reported)) =
            matched_encoder_report(indices, local, &items[index].content_id, params)
        else {
            continue;
        };
        if let Some(metadata) = reported
            .get("metadata")
            .and_then(Value::as_object)
            .filter(|metadata| !metadata.is_empty())
        {
            flatten_metadata(metadata)?;
        }
    }
    Ok(())
}

fn reject_unusable_item_indices(indices: &[usize], reply: &Value) -> Result<(), EpdError> {
    if indices.len() <= 1 {
        return Ok(());
    }
    let Some(params) = reply.get("ec_transfer_params").and_then(Value::as_object) else {
        return Ok(());
    };
    let mut seen = HashSet::new();
    for reported in params.values() {
        let Some(item_indices) = reported.get("item_indices").and_then(Value::as_array) else {
            continue;
        };
        for local in item_indices {
            let local = local
                .as_u64()
                .map(|v| v as usize)
                .filter(|&v| v < indices.len())
                .ok_or_else(|| (StatusCode::BAD_GATEWAY, "Invalid encoder item index".into()))?;
            if !seen.insert(local) {
                return Err((
                    StatusCode::BAD_GATEWAY,
                    "Duplicate encoder item index".into(),
                ));
            }
        }
    }
    Ok(())
}

fn flatten_metadata(metadata: &Map<String, Value>) -> Result<Map<String, Value>, EpdError> {
    metadata
        .iter()
        .map(|(key, value)| {
            let values = value.as_array().ok_or_else(|| {
                (
                    StatusCode::BAD_GATEWAY,
                    "Encoder metadata must contain numeric arrays".into(),
                )
            })?;
            let mut flat = Vec::new();
            for value in values {
                match value {
                    Value::Array(values) => flat.extend(values.iter().cloned()),
                    value => flat.push(value.clone()),
                }
            }
            if !flat.iter().all(Value::is_number) {
                return Err((
                    StatusCode::BAD_GATEWAY,
                    "Encoder metadata must contain numeric arrays".into(),
                ));
            }
            Ok((key.clone(), Value::Array(flat)))
        })
        .collect()
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use axum::{extract::State, routing::post, Json, Router};
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    #[derive(Clone)]
    struct MockEncoder {
        mode: &'static str,
        seen: Arc<Mutex<Vec<Value>>>,
    }

    async fn encode(
        State(state): State<MockEncoder>,
        Json(body): Json<Value>,
    ) -> (StatusCode, Json<Value>) {
        {
            let mut seen = state.seen.lock().unwrap();
            seen.push(body.clone());
        }
        if state.mode == "fail" {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error":"unavailable"})),
            );
        }
        // Batched requests carry several media parts; dedupe identical media
        // into one entry and report positions via item_indices, like vLLM.
        let content = body["messages"][0]["content"].as_array().unwrap();
        let mut positions: Vec<(String, Vec<usize>)> = Vec::new();
        for (index, part) in content.iter().enumerate() {
            let uuid = part["uuid"].as_str().unwrap().to_owned();
            match positions.iter_mut().find(|(u, _)| *u == uuid) {
                Some((_, indices)) => indices.push(index),
                None => positions.push((uuid, vec![index])),
            }
        }
        let mut params = Map::new();
        for (uuid, mut indices) in positions {
            if state.mode == "mixed" {
                // Report only the later item of a batch, leaving the first
                // unreported (e.g. an encoder-side processor cache hit).
                indices = indices.into_iter().skip(1).collect();
            }
            if indices.is_empty() {
                continue;
            }
            let metadata = match state.mode {
                "empty" => json!({}),
                "invalid" => json!({"image_grid_thw": ["invalid"]}),
                _ => json!({"image_grid_thw": [[1, 2, 3]]}),
            };
            params.insert(
                format!("engine-{uuid}"),
                json!({
                    "metadata": metadata,
                    "item_indices": indices,
                    "peer_host": "encoder",
                    "peer_port": 4321,
                    "size_bytes": 128,
                }),
            );
        }
        if state.mode == "unused-bad" {
            params.insert(
                "unused".into(),
                json!({"metadata": {"image_grid_thw": "not-an-array"}}),
            );
        }
        (StatusCode::OK, Json(json!({"ec_transfer_params": params})))
    }

    async fn mock(
        mode: &'static str,
    ) -> (
        EncoderStage,
        Arc<Mutex<Vec<Value>>>,
        tokio::task::JoinHandle<()>,
    ) {
        let state = MockEncoder {
            mode,
            seen: Arc::new(Mutex::new(Vec::new())),
        };
        let seen = state.seen.clone();
        let app = Router::new()
            .route("/v1/chat/completions", post(encode))
            .with_state(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let stage = EncoderStage::new(EpdConfig {
            encoder_urls: vec![url],
            consumer_zmq_addrs: Default::default(),
        });
        (stage, seen, server)
    }

    fn request() -> Value {
        json!({
            "model": "test",
            "stream": true,
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": false},
            "mm_processor_kwargs": {"min_pixels": 64},
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                    {"type": "text", "text": "compare"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                ],
            }],
        })
    }

    #[tokio::test]
    async fn duplicate_images_keep_positions_and_distinct_transfers() {
        let (stage, seen, server) = mock("normal").await;
        let mut input = request();
        input["ec_transfer_params"] = json!({
            "opaque": {"backend_field": 42},
            "ec_items": [{"mm_hash": "existing", "transfer_id": "existing-transfer"}],
        });
        let (body, pending) = stage
            .prepare(&Client::new(), input.clone(), "pd", None, None)
            .await
            .unwrap();
        assert!(pending.is_none());
        let content = &body["messages"][0]["content"];
        assert_eq!(
            content[0]["image_embeds"]["image_grid_thw"],
            json!([1, 2, 3])
        );
        assert_eq!(content[1], input["messages"][0]["content"][1]);
        assert_eq!(content[0]["uuid"], content[2]["uuid"]);
        let transfers = &body["ec_transfer_params"]["ec_items"];
        assert_eq!(transfers.as_array().unwrap().len(), 3);
        assert_eq!(transfers[0], input["ec_transfer_params"]["ec_items"][0]);
        assert_eq!(
            body["ec_transfer_params"]["opaque"],
            input["ec_transfer_params"]["opaque"]
        );
        assert_eq!(transfers[1]["mm_hash"], transfers[2]["mm_hash"]);
        assert_ne!(transfers[1]["transfer_id"], transfers[2]["transfer_id"]);
        assert_eq!(
            transfers[1]["mm_hash"],
            format!("engine-{}", content[0]["uuid"].as_str().unwrap())
        );
        assert_eq!(
            body["ec_transfer_params"][transfers[1]["mm_hash"].as_str().unwrap()]["peer_port"],
            4321
        );
        assert!(body["ec_transfer_params"]
            .get(content[0]["uuid"].as_str().unwrap())
            .is_none());
        assert_eq!(body["stream"], true);
        assert_eq!(body["chat_template_kwargs"], input["chat_template_kwargs"]);
        let requests = seen.lock().unwrap();
        // Both images round-robin onto the single encoder and are batched
        // into one request.
        assert_eq!(requests.len(), 1);
        let request = &requests[0];
        assert!(request["stream"] == false && request.get("max_tokens").is_none());
        assert_eq!(request["mm_processor_kwargs"], input["mm_processor_kwargs"]);
        let sent = request["messages"][0]["content"].as_array().unwrap();
        assert_eq!(sent.len(), 2);
        assert!(sent.iter().all(|part| part["uuid"].is_string()));
        server.abort();
    }

    #[tokio::test]
    async fn ec_items_follow_media_order_across_encoders() {
        // Images [A, B, A] round-robin onto two encoders: E0 gets [A, A]
        // batched, E1 gets [B]. ec_items must stay in media order
        // [A, B, A] so the consumer's positional transfer mapping cancels
        // every reservation on request finish.
        let spawn = || async {
            let state = MockEncoder {
                mode: "normal",
                seen: Arc::new(Mutex::new(Vec::new())),
            };
            let seen = state.seen.clone();
            let app = Router::new()
                .route("/v1/chat/completions", post(encode))
                .with_state(state);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            (url, seen, server)
        };
        let (url0, seen0, server0) = spawn().await;
        let (url1, seen1, server1) = spawn().await;
        let stage = EncoderStage::new(EpdConfig {
            encoder_urls: vec![url0, url1],
            consumer_zmq_addrs: Default::default(),
        });
        let input = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,def"}},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                ],
            }],
        });
        let (body, _) = stage
            .prepare(&Client::new(), input, "pd", None, None)
            .await
            .unwrap();
        // The split across two encoders actually happened.
        assert_eq!(seen0.lock().unwrap().len(), 1);
        assert_eq!(seen1.lock().unwrap().len(), 1);
        assert_eq!(
            seen0.lock().unwrap()[0]["messages"][0]["content"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        let content = &body["messages"][0]["content"];
        let uuid_a = content[0]["uuid"].as_str().unwrap();
        let uuid_b = content[1]["uuid"].as_str().unwrap();
        assert_ne!(uuid_a, uuid_b);
        assert_eq!(content[2]["uuid"].as_str().unwrap(), uuid_a);
        let hashes: Vec<String> = body["ec_transfer_params"]["ec_items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item["mm_hash"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(
            hashes,
            [
                format!("engine-{uuid_a}"),
                format!("engine-{uuid_b}"),
                format!("engine-{uuid_a}"),
            ]
        );
        server0.abort();
        server1.abort();
    }

    #[tokio::test]
    async fn existing_and_new_transfers_follow_content_order() {
        let (stage, _, server) = mock("normal").await;
        let embed = json!({
            "type": "image_embeds",
            "image_embeds": {"image_grid_thw": [1, 2, 3]},
            "uuid": "cached",
        });
        let raw = json!({"type": "image_url", "image_url": {"url": "new-image"}});
        let cached = json!({"mm_hash": "cached-hash", "transfer_id": "cached-transfer"});
        for content in [json!([raw, embed]), json!([embed, raw])] {
            let raw_index = usize::from(content[0]["type"] == "image_embeds");
            let input = json!({
                "messages": [{"role": "user", "content": content}],
                "ec_transfer_params": {
                    "cached-hash": {"peer_port": 42},
                    "ec_items": [cached],
                },
            });
            let (body, _) = stage
                .prepare(&Client::new(), input, "pd", None, None)
                .await
                .unwrap();
            let transfers = body["ec_transfer_params"]["ec_items"].as_array().unwrap();
            assert_eq!(transfers.len(), 2);
            assert_eq!(transfers[1 - raw_index], cached);
            assert_ne!(transfers[raw_index]["transfer_id"], cached["transfer_id"]);
            assert_eq!(body["messages"][0]["content"][1 - raw_index], embed);
            assert_eq!(body["ec_transfer_params"]["cached-hash"]["peer_port"], 42);
        }
        server.abort();
    }

    #[tokio::test]
    async fn missing_metadata_keeps_raw_media_with_uuid_and_forwards_transfers() {
        let (stage, seen, server) = mock("empty").await;
        let mut input = request();
        input["ec_transfer_params"] = json!({
            "opaque": {"backend_field": 42},
            "ec_items": [{"mm_hash": "existing", "transfer_id": "existing-transfer"}],
        });
        let (body, _) = stage
            .prepare(&Client::new(), input.clone(), "pd", None, None)
            .await
            .unwrap();
        // Raw media is kept with the content-derived uuid pinned, so the
        // consumer derives the same mm_hash and can reuse the embedding.
        let seen = seen.lock().unwrap();
        let uuid = seen[0]["messages"][0]["content"][0]["uuid"]
            .as_str()
            .unwrap()
            .to_owned();
        let content = &body["messages"][0]["content"];
        for index in [0, 2] {
            let mut expected = input["messages"][0]["content"][index].clone();
            expected["uuid"] = json!(uuid);
            assert_eq!(content[index], expected);
        }
        assert_eq!(content[1], input["messages"][0]["content"][1]);
        assert_eq!(
            body["ec_transfer_params"]["opaque"],
            input["ec_transfer_params"]["opaque"]
        );
        // Raw-fallback transfers are forwarded to the consumer, not abandoned.
        let transfers = body["ec_transfer_params"]["ec_items"].as_array().unwrap();
        assert_eq!(transfers.len(), 3);
        assert_eq!(transfers[0], input["ec_transfer_params"]["ec_items"][0]);
        assert_eq!(transfers[1]["mm_hash"], format!("engine-{uuid}"));
        assert_ne!(transfers[1]["transfer_id"], transfers[2]["transfer_id"]);
        let handle = &body["ec_transfer_params"][format!("engine-{uuid}")];
        assert_eq!(handle["metadata"], json!({}));
        assert_eq!(handle["peer_port"], 4321);
        server.abort();
    }

    #[tokio::test]
    async fn encoder_failure_does_not_forward_metadata_only_input() {
        let (stage, _, server) = mock("fail").await;
        let error = stage
            .prepare(&Client::new(), request(), "pd", None, None)
            .await
            .err()
            .unwrap();
        assert_eq!(error.0, StatusCode::SERVICE_UNAVAILABLE);
        server.abort();
    }

    #[tokio::test]
    async fn failed_encoder_cancels_a_blocked_sibling() {
        let gate = CancelGate::new();
        let slow = Router::new()
            .route("/v1/chat/completions", post(slow_encode))
            .with_state(gate.clone());
        let fail = Router::new()
            .route("/v1/chat/completions", post(fail_encode))
            .with_state(gate.clone());
        let slow_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let fail_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let slow_url = format!("http://{}", slow_listener.local_addr().unwrap());
        let fail_url = format!("http://{}", fail_listener.local_addr().unwrap());
        let slow_server =
            tokio::spawn(async move { axum::serve(slow_listener, slow).await.unwrap() });
        let fail_server =
            tokio::spawn(async move { axum::serve(fail_listener, fail).await.unwrap() });
        let stage = EncoderStage::new(EpdConfig {
            encoder_urls: vec![fail_url, slow_url],
            consumer_zmq_addrs: Default::default(),
        });
        let input = json!({
            "model": "test",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "http://example.test/a.png"}},
                    {"type": "image_url", "image_url": {"url": "http://example.test/b.png"}},
                ],
            }],
        });
        let started = Instant::now();
        let error = stage
            .prepare(&Client::new(), input, "pd", None, None)
            .await
            .err()
            .unwrap();
        assert_eq!(error.0, StatusCode::SERVICE_UNAVAILABLE);
        assert!(started.elapsed() < Duration::from_secs(2));
        let became_cancelled = tokio::time::timeout(Duration::from_secs(2), async {
            while !gate.cancelled.load(Ordering::SeqCst) {
                tokio::task::yield_now().await;
            }
        })
        .await;
        assert!(became_cancelled.is_ok());
        slow_server.abort();
        fail_server.abort();
    }

    #[tokio::test]
    async fn failed_encoder_cancels_a_blocked_sibling_past_join_all_limit() {
        // 31 singleton groups used to cross futures-util's try_join_all
        // threshold of 30, where a later error waited for every earlier
        // group. `FuturesUnordered` has no such threshold. This fails if the
        // fan-out is switched back to `try_join_all`. Group 0 blocks on the
        // first encoder. Group 1 returns 503. The stage must return without
        // waiting out the blocked call.
        let gate = CancelGate::new();
        let slow = Router::new()
            .route("/v1/chat/completions", post(slow_encode))
            .with_state(gate.clone());
        let fail = Router::new()
            .route("/v1/chat/completions", post(fail_encode))
            .with_state(gate.clone());
        let slow_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let fail_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let slow_url = format!("http://{}", slow_listener.local_addr().unwrap());
        let fail_url = format!("http://{}", fail_listener.local_addr().unwrap());
        let slow_server =
            tokio::spawn(async move { axum::serve(slow_listener, slow).await.unwrap() });
        let fail_server =
            tokio::spawn(async move { axum::serve(fail_listener, fail).await.unwrap() });
        let stage = EncoderStage::new(EpdConfig {
            encoder_urls: vec![slow_url, fail_url],
            consumer_zmq_addrs: Default::default(),
        });
        let content: Vec<_> = (0..31)
            .map(|index| {
                json!({
                    "type": "audio_url",
                    "audio_url": {"url": format!("http://example.test/{index}.wav")},
                })
            })
            .collect();
        let input = json!({
            "model": "test",
            "messages": [{"role": "user", "content": content}],
        });
        let started = Instant::now();
        let error = stage
            .prepare(&Client::new(), input, "pd", None, None)
            .await
            .err()
            .unwrap();
        assert_eq!(error.0, StatusCode::SERVICE_UNAVAILABLE);
        assert!(started.elapsed() < Duration::from_secs(2));
        let became_cancelled = tokio::time::timeout(Duration::from_secs(2), async {
            while !gate.cancelled.load(Ordering::SeqCst) {
                tokio::task::yield_now().await;
            }
        })
        .await;
        assert!(became_cancelled.is_ok());
        slow_server.abort();
        fail_server.abort();
    }

    #[tokio::test]
    async fn duplicate_item_index_cancels_a_blocked_sibling() {
        // Three images on two encoders: the first batches two items and
        // returns 200 with a repeated item index. That reply is already a
        // 502, so the blocked sibling must be cancelled rather than awaited.
        let gate = CancelGate::new();
        let slow = Router::new()
            .route("/v1/chat/completions", post(slow_encode))
            .with_state(gate.clone());
        let duplicate = Router::new()
            .route("/v1/chat/completions", post(duplicate_index_encode))
            .with_state(gate.clone());
        let slow_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let duplicate_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let slow_url = format!("http://{}", slow_listener.local_addr().unwrap());
        let duplicate_url = format!("http://{}", duplicate_listener.local_addr().unwrap());
        let slow_server =
            tokio::spawn(async move { axum::serve(slow_listener, slow).await.unwrap() });
        let duplicate_server =
            tokio::spawn(async move { axum::serve(duplicate_listener, duplicate).await.unwrap() });
        let stage = EncoderStage::new(EpdConfig {
            encoder_urls: vec![duplicate_url, slow_url],
            consumer_zmq_addrs: Default::default(),
        });
        let input = json!({
            "model": "test",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "http://example.test/a.png"}},
                    {"type": "image_url", "image_url": {"url": "http://example.test/b.png"}},
                    {"type": "image_url", "image_url": {"url": "http://example.test/c.png"}},
                ],
            }],
        });
        let started = Instant::now();
        let error = stage
            .prepare(&Client::new(), input, "pd", None, None)
            .await
            .err()
            .unwrap();
        assert_eq!(error.0, StatusCode::BAD_GATEWAY);
        assert_eq!(error.1, "Duplicate encoder item index");
        assert!(started.elapsed() < Duration::from_secs(2));
        let became_cancelled = tokio::time::timeout(Duration::from_secs(2), async {
            while !gate.cancelled.load(Ordering::SeqCst) {
                tokio::task::yield_now().await;
            }
        })
        .await;
        assert!(became_cancelled.is_ok());
        slow_server.abort();
        duplicate_server.abort();
    }

    #[tokio::test]
    async fn malformed_matched_metadata_cancels_a_blocked_sibling() {
        // Two singleton image groups. The fast encoder's only report is the
        // match, and its metadata is not a numeric array. The sibling is
        // already inside its handler, so the 502 must cancel it.
        let gate = CancelGate::new();
        let slow = Router::new()
            .route("/v1/chat/completions", post(slow_encode))
            .with_state(gate.clone());
        let malformed = Router::new()
            .route("/v1/chat/completions", post(malformed_metadata_encode))
            .with_state(gate.clone());
        let slow_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let malformed_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let slow_url = format!("http://{}", slow_listener.local_addr().unwrap());
        let malformed_url = format!("http://{}", malformed_listener.local_addr().unwrap());
        let slow_server =
            tokio::spawn(async move { axum::serve(slow_listener, slow).await.unwrap() });
        let malformed_server =
            tokio::spawn(async move { axum::serve(malformed_listener, malformed).await.unwrap() });
        let stage = EncoderStage::new(EpdConfig {
            encoder_urls: vec![malformed_url, slow_url],
            consumer_zmq_addrs: Default::default(),
        });
        let input = json!({
            "model": "test",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "http://example.test/a.png"}},
                    {"type": "image_url", "image_url": {"url": "http://example.test/b.png"}},
                ],
            }],
        });
        let started = Instant::now();
        let error = stage
            .prepare(&Client::new(), input, "pd", None, None)
            .await
            .err()
            .unwrap();
        assert_eq!(error.0, StatusCode::BAD_GATEWAY);
        assert_eq!(error.1, "Encoder metadata must contain numeric arrays");
        assert!(started.elapsed() < Duration::from_secs(2));
        let became_cancelled = tokio::time::timeout(Duration::from_secs(2), async {
            while !gate.cancelled.load(Ordering::SeqCst) {
                tokio::task::yield_now().await;
            }
        })
        .await;
        assert!(became_cancelled.is_ok());
        slow_server.abort();
        malformed_server.abort();
    }

    #[tokio::test]
    async fn unused_metadata_does_not_reject_a_matched_group() {
        let (stage, _, server) = mock("unused-bad").await;
        let (body, _) = stage
            .prepare(&Client::new(), request(), "pd", None, None)
            .await
            .unwrap();
        let content = &body["messages"][0]["content"];
        assert_eq!(
            content[0]["image_embeds"]["image_grid_thw"],
            json!([1, 2, 3])
        );
        assert_eq!(
            content[2]["image_embeds"]["image_grid_thw"],
            json!([1, 2, 3])
        );
        server.abort();
    }

    struct CancelGate {
        cancelled: AtomicBool,
        started: tokio::sync::Notify,
    }

    impl CancelGate {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                cancelled: AtomicBool::new(false),
                started: tokio::sync::Notify::new(),
            })
        }
    }

    struct CancelOnDrop(Arc<CancelGate>);

    impl Drop for CancelOnDrop {
        fn drop(&mut self) {
            self.0.cancelled.store(true, Ordering::SeqCst);
        }
    }

    async fn slow_encode(State(gate): State<Arc<CancelGate>>) -> StatusCode {
        let _mark = CancelOnDrop(gate.clone());
        gate.started.notify_one();
        tokio::time::sleep(Duration::from_secs(30)).await;
        StatusCode::OK
    }

    async fn fail_encode(State(gate): State<Arc<CancelGate>>) -> StatusCode {
        gate.started.notified().await;
        StatusCode::SERVICE_UNAVAILABLE
    }

    async fn duplicate_index_encode(State(gate): State<Arc<CancelGate>>) -> Json<Value> {
        gate.started.notified().await;
        Json(json!({
            "ec_transfer_params": {
                "engine-dup": {
                    "metadata": {"image_grid_thw": [[1, 2, 3]]},
                    "item_indices": [0, 0],
                }
            }
        }))
    }

    async fn malformed_metadata_encode(State(gate): State<Arc<CancelGate>>) -> Json<Value> {
        gate.started.notified().await;
        Json(json!({
            "ec_transfer_params": {
                "matched": {
                    "metadata": {"image_grid_thw": "not-an-array"},
                }
            }
        }))
    }

    #[tokio::test]
    async fn existing_embeds_bypass_encoders() {
        let (stage, seen, server) = mock("normal").await;
        let input = json!({
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "image_embeds",
                    "image_embeds": {"image_grid_thw": [1, 2, 3]},
                    "uuid": "known",
                }],
            }],
        });
        let (body, _) = stage
            .prepare(&Client::new(), input.clone(), "pd", None, None)
            .await
            .unwrap();
        assert_eq!(input, body);
        assert!(seen.lock().unwrap().is_empty());
        server.abort();
    }

    #[tokio::test]
    async fn abandoned_pushes_cancel_all_consumer_shards() {
        for mode in [
            "normal",
            "empty",
            "mixed",
            "invalid",
            "fail",
            "cancel_error",
        ] {
            let (mut stage, seen, server) = mock(mode).await;
            let (send_address, recv_address) = tokio::sync::oneshot::channel();
            let control = tokio::task::spawn_blocking(move || {
                let context = zmq::Context::new();
                let sockets = [0, 1].map(|_| {
                    let socket = context.socket(zmq::REP).unwrap();
                    socket.set_rcvtimeo(5000).unwrap();
                    socket.set_sndtimeo(5000).unwrap();
                    socket.set_linger(0).unwrap();
                    socket.bind("tcp://127.0.0.1:*").unwrap();
                    socket
                });
                let addresses = sockets
                    .each_ref()
                    .map(|s| s.get_last_endpoint().unwrap().unwrap());
                let ports = addresses
                    .each_ref()
                    .map(|a| a.rsplit_once(':').unwrap().1.parse::<u16>().unwrap());
                send_address.send(addresses[0].clone()).unwrap();
                let discovery: Value =
                    serde_json::from_slice(&sockets[0].recv_bytes(0).unwrap()).unwrap();
                assert_eq!(discovery, json!({"op": "peers"}));
                sockets[0]
                    .send(
                        json!({"ok": true, "result": {"ports": ports}})
                            .to_string()
                            .as_bytes(),
                        0,
                    )
                    .unwrap();
                let mut cancelled = [Vec::new(), Vec::new()];
                // "mixed" leaves the unreported item's transfer abandoned while
                // the reported one is disarmed below.
                let expected = if mode == "mixed" { 1 } else { 2 };
                for (rank, socket) in sockets.iter().enumerate() {
                    for _ in 0..expected {
                        let message: Value =
                            serde_json::from_slice(&socket.recv_bytes(0).unwrap()).unwrap();
                        cancelled[rank].push(message);
                        let response = if mode == "cancel_error" && rank == 0 {
                            json!({"ok": false, "error": "injected failure"})
                        } else {
                            json!({"ok": true, "result": {"cancelled": true}})
                        };
                        socket.send(response.to_string().as_bytes(), 0).unwrap();
                    }
                }
                cancelled
            });
            let address = recv_address.await.unwrap();
            stage
                .config
                .consumer_zmq_addrs
                .insert("selected-pd".into(), address.clone());
            let result = stage
                .prepare(&Client::new(), request(), "selected-pd", None, None)
                .await;
            let ids: Vec<Value> = seen
                .lock()
                .unwrap()
                .iter()
                .flat_map(|r| {
                    assert_eq!(r["ec_transfer_params"]["consumer_zmq"], address);
                    r["ec_transfer_params"]["ec_items"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|entry| entry["transfer_id"].clone())
                        .collect::<Vec<_>>()
                })
                .collect();
            if matches!(mode, "invalid" | "fail") {
                assert!(result.is_err());
            } else {
                let (_, mut pending) = result.unwrap();
                if mode == "mixed" {
                    let pending = pending.as_mut().unwrap();
                    assert_eq!(pending.transfer_ids.len(), 1);
                    pending.disarm();
                }
                drop(pending);
            }
            let cancelled = control.await.unwrap();
            assert_eq!(cancelled[0], cancelled[1]);
            assert!(cancelled[0].iter().all(|r| r["op"] == "cancel"
                && r["abandon"] == true
                && ids.contains(&r["transfer_id"])));
            if mode == "mixed" {
                assert_eq!(cancelled[0][0]["transfer_id"], ids[0]);
            } else {
                assert_ne!(
                    cancelled[0][0]["transfer_id"],
                    cancelled[0][1]["transfer_id"]
                );
            }
            server.abort();
        }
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
