//! HTTP EPD: each encoder gets an OpenAI chat of its media parts, and the
//! consumer gets the client's body with every encoded part rewritten to
//! `*_embeds` metadata and its transfer listed in `ec_transfer_params`.

use super::{
    ec_item, encoder_request_id, new_transfer_id, push_params, stage_request_id, EcTransferGuard,
    EncoderStage, EpdError,
};
use crate::protocols::media::{media_part_kind, MediaPartKind};
use axum::http::{HeaderMap, StatusCode};
use reqwest::{Client, RequestBuilder};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::time::Instant;

struct MediaItem {
    message_index: usize,
    content_index: usize,
    kind: MediaPartKind,
    content_id: String,
    transfer_id: String,
    media: Value,
}

impl EncoderStage {
    /// Encode `body`'s media and rewrite it for the consumer at
    /// `consumer_url`. Returns the guard to disarm once it accepted the request.
    pub(in crate::routers::http) async fn prepare(
        &self,
        client: &Client,
        mut body: Value,
        consumer_url: &str,
        headers: Option<&HeaderMap>,
        api_key: Option<&str>,
    ) -> Result<(Value, Option<EcTransferGuard>), EpdError> {
        let started = Instant::now();
        if !self.config.consumer_zmq_addrs.is_empty()
            && super::super::dp_utils::extract_dp_rank(consumer_url).is_ok()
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
                if media_part_kind(item).is_some_and(MediaPartKind::is_embeds) {
                    embed_positions.push((message_index, content_index));
                }
            }
        }
        let mut pending = self.consumer_transfers(
            consumer_url,
            items.iter().map(|item| item.transfer_id.as_str()),
        )?;
        let control_addr = pending.as_ref().map(|guard| guard.control_addr.clone());
        let request_id = stage_request_id(headers);
        let modalities: Vec<_> = items.iter().map(|item| item.kind.modality()).collect();
        let groups = self.assign(&modalities);
        let replies = self
            .fan_out(
                &groups,
                |group, encoder_url| {
                    let first = group.items[0];
                    let mut request = client
                        .post(format!(
                            "{}/v1/chat/completions",
                            encoder_url.trim_end_matches('/')
                        ))
                        .header(
                            "x-request-id",
                            encoder_request_id(&request_id, first, &items[first].transfer_id),
                        );
                    if let Some(key) = api_key {
                        request = request.bearer_auth(key);
                    } else if let Some(auth) = headers.and_then(|h| h.get("authorization")) {
                        request = request.header("authorization", auth);
                    }
                    encode_group(
                        request,
                        &items,
                        &group.items,
                        &body,
                        control_addr.as_deref(),
                    )
                },
                // A 2xx body can already be unusable. Metadata is checked
                // only for the entry this group would actually apply.
                |group, reply| {
                    reject_unusable_item_indices(&group.items, reply)?;
                    reject_unusable_matched_metadata(&group.items, &items, reply)
                },
            )
            .await?;
        let mut handles = Map::new();
        // Sort transfers by content position, including caller-supplied embeds.
        let mut transfers = Vec::new();
        let mut used_transfer_ids = Vec::new();
        let mut rewritten = 0;
        for (group, mut reply) in groups.iter().zip(replies) {
            let indices = &group.items;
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
                    let kind = item.kind.embeds().type_name();
                    body["messages"][item.message_index]["content"][item.content_index] = json!({
                        "type": kind,
                        (kind): metadata,
                        "uuid": item.content_id,
                    });
                    rewritten += 1;
                } else {
                    // The encoder reported no placeholder metadata (e.g. a
                    // processor cache hit): keep the raw media with its uuid
                    // pinned and hand the transfer to the consumer, which can
                    // then reuse the published embedding after re-preprocessing
                    // instead of abandoning the transfer.
                    body["messages"][item.message_index]["content"][item.content_index] =
                        item.media.clone();
                }
                transfers.push((
                    (item.message_index, item.content_index),
                    ec_item(&hash, &item.transfer_id),
                ));
                used_transfer_ids.push(item.transfer_id.clone());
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
            let kind = match media_part_kind(item) {
                Some(
                    kind @ (MediaPartKind::ImageUrl
                    | MediaPartKind::VideoUrl
                    | MediaPartKind::AudioUrl),
                ) => kind,
                _ => continue,
            };
            let name = kind.type_name();
            let url = item[name]["url"]
                .as_str()
                .filter(|v| !v.is_empty())
                .ok_or_else(|| {
                    (
                        StatusCode::BAD_REQUEST,
                        format!("{name}.url must be a nonempty string"),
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
            let mut media = item.clone();
            media["uuid"] = json!(content_id);
            items.push(MediaItem {
                message_index,
                content_index,
                kind,
                content_id,
                transfer_id: new_transfer_id(),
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
        payload["ec_transfer_params"] = Value::Object(push_params(
            control_addr,
            indices.iter().map(|&i| items[i].transfer_id.as_str()),
        ));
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
mod tests;
