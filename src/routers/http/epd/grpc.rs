//! EXPERIMENTAL: E→PD over gRPC, against vLLM's token-level handoff
//! (`ResponseOptions.prompt_media`, `PromptInfo.media`); the worker contract
//! is `backend::encoder`. Rust gRPC EPD with Prompt.Media needs vLLM 0.36.0
//! or later. `--epd-config` refuses startup and later worker adds when a
//! gRPC encoder or consumer reports an older engine version, or an empty or
//! unreadable version: an older encoder cannot return `PromptInfo.media`, so
//! every request would be encoded and then sent raw, and an older consumer
//! cannot take the features. In E→P→D, "PD" below is P; D gets the
//! same media and prompt without `ec_transfer_params`.
//!
//! Each encoder call gets the request's text plus that group's markers, so
//! the vision-token budget matches direct PD. Splicing the encoders'
//! placeholder ranges into PD's marker prompt gives PD's exact prompt for
//! KV-aware selection and admission. Without Mooncake the stage runs before
//! selection; Mooncake needs the consumer's address first, so it still runs
//! after selection and routes on the marker prompt.
//!
//! When every item is featured, PD loads the embeddings from the EC
//! connector. Otherwise every item goes raw and PD preprocesses them all. A
//! Mooncake consumer that still sees `ec_transfer_params` waits for a push
//! instead of encoding locally, so that fallback omits the handles and
//! cancels the pushes. In E→P→D that fallback runs P first: D gets the
//! expanded prompt and features P returns, never the raw media.
//!
//! Item identity is the engine's: only a caller's uuid is forwarded, and the
//! encoder-cache key comes from the encoder's feature. An encoder that
//! rejects the request fails it as the encoder's verdict; an unreachable or
//! failing encoder leaves its items to PD.

use super::{
    ec_item, encoder_request_id, new_transfer_id, push_params, stage_request_id, EcTransferGuard,
    EncoderStage, EpdError,
};
use crate::backend::convert::chat_to_generate_request;
use crate::backend::encoder::{
    collect_media_parts, splice_media, EncoderCall, EncoderError, EncoderOptions, EncoderReply,
    MediaPart, Published,
};
use crate::backend::frontend::{
    EngineFrontend, GrpcMedia, MediaPartSource, MediaState, PreparedRequest,
};
use axum::http::{HeaderMap, StatusCode};
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Response extension marking an encoder-stage failure. The regular router's
/// retry loop returns it as-is: not retried and not charged to the PD worker.
#[derive(Clone, Copy, Debug)]
pub(in crate::routers::http) struct EncoderStageFailure;

/// One media part, in placeholder order.
#[derive(Clone, Debug)]
struct Item {
    part: MediaPart,
    transfer_id: String,
}

impl EncoderStage {
    /// Encode `prepared`'s pending media; a no-op once encoded.
    /// `consumer_url` matters only for Mooncake. Returns the guard to disarm
    /// once PD accepted the request.
    pub(in crate::routers::http) async fn prepare_grpc(
        &self,
        frontend: &EngineFrontend,
        prepared: &mut PreparedRequest,
        consumer_url: &str,
        headers: Option<&HeaderMap>,
    ) -> Result<Option<EcTransferGuard>, EpdError> {
        let Some(MediaState::Pending { order }) = prepared.media() else {
            return Ok(None);
        };
        let request = prepared.request.as_ref();
        if request.other.contains_key("ec_transfer_params") {
            return Err((
                StatusCode::BAD_REQUEST,
                "ec_transfer_params is not supported by experimental gRPC EPD".into(),
            ));
        }
        let body = serde_json::to_value(request)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let parts = collect_media_parts(&body).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        let items = parts
            .into_iter()
            .map(|part| Item {
                part,
                transfer_id: new_transfer_id(),
            })
            .collect();
        let items = place_items(items, order.as_deref())?;
        let markers: Vec<Option<Vec<u32>>> = items
            .iter()
            .map(|item| prepared.handle.media_marker(item.part.modality))
            .collect();
        let request_id = stage_request_id(headers);
        self.encode_items(
            frontend,
            prepared,
            items,
            &markers,
            consumer_url,
            &request_id,
        )
        .await
    }

    /// [`Self::prepare_grpc`] once the items and their template markers are
    /// known; split out so tests can pin the markers.
    async fn encode_items(
        &self,
        frontend: &EngineFrontend,
        prepared: &mut PreparedRequest,
        items: Vec<Item>,
        markers: &[Option<Vec<u32>>],
        consumer_url: &str,
        request_id: &str,
    ) -> Result<Option<EcTransferGuard>, EpdError> {
        let started = Instant::now();
        if items.is_empty() {
            prepared.set_media(GrpcMedia::default());
            return Ok(None);
        }
        // Fields the consumer request cannot carry are refused before an
        // encoder spends time on the media.
        chat_to_generate_request(&prepared.request, Vec::new(), String::new())
            .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        let options = EncoderOptions::from_request(&prepared.request)
            .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        let mut pending = self.consumer_transfers(
            consumer_url,
            items.iter().map(|item| item.transfer_id.as_str()),
        )?;
        let control_addr = pending.as_ref().map(|guard| guard.control_addr.clone());

        // Without a marker per item no encoder prompt exists; PD computes all.
        let markers: Option<Vec<Vec<u32>>> = markers.iter().cloned().collect();
        let groups = match &markers {
            Some(_) => {
                let modalities: Vec<_> = items.iter().map(|item| item.part.modality).collect();
                self.assign(&modalities)
            }
            None => {
                warn_once(
                    &MISSING_MARKER,
                    request_id,
                    "model has no placeholder marker for a media item; PD computes every item",
                );
                Vec::new()
            }
        };
        let marker_ids = markers.as_deref().unwrap_or_default();
        let prompt = prepared.tokenized.token_ids.clone();
        let positions = markers.as_ref().and_then(|markers| {
            marker_positions(&prompt, markers)
                .inspect_err(|error| {
                    warn_once(
                        &MARKERS_NOT_FOUND,
                        request_id,
                        &format!("EPD markers not found in PD's prompt; PD preprocesses every item: {error}"),
                    );
                })
                .ok()
        });
        // A hard rejection is the request's fault, so PD would fail the same
        // way: it ends the fan-out. A transport or encoder failure does not:
        // those items degrade to raw media and the rest is still useful.
        let replies = self
            .fan_out(
                &groups,
                |group, encoder_url| {
                    let first = group.items[0];
                    let call = EncoderCall {
                        engine_request_id: encoder_request_id(
                            request_id,
                            first,
                            &items[first].transfer_id,
                        ),
                        prompt_ids: match positions.as_deref() {
                            Some(positions) => {
                                encoder_budget_prompt(&prompt, marker_ids, positions, &group.items)
                            }
                            None => group
                                .items
                                .iter()
                                .flat_map(|&index| marker_ids[index].iter().copied())
                                .collect(),
                        },
                        parts: group
                            .items
                            .iter()
                            .map(|&index| &items[index].part)
                            .collect(),
                        ec_transfer_params: control_addr.as_deref().map(|control_addr| {
                            push_params(
                                control_addr,
                                group
                                    .items
                                    .iter()
                                    .map(|&index| items[index].transfer_id.as_str()),
                            )
                        }),
                    };
                    let options = &options;
                    async move { Ok(frontend.encode_media(encoder_url, options, call).await) }
                },
                |_, reply| match reply {
                    Err(EncoderError::Rejected { status, message }) => {
                        Err((*status, message.clone()))
                    }
                    _ => Ok(()),
                },
            )
            .await?;

        let mut outcomes: Vec<Option<Published>> = vec![None; items.len()];
        let mut handles = Map::new();
        let mut failed_calls = 0;
        for (group, reply) in groups.iter().zip(replies) {
            match reply {
                Ok(EncoderReply {
                    items: published,
                    ec_transfer_params,
                }) => {
                    for (&index, published) in group.items.iter().zip(published) {
                        outcomes[index] = published;
                    }
                    handles.extend(ec_transfer_params);
                }
                Err(error) => {
                    failed_calls += 1;
                    tracing::warn!(
                        %request_id,
                        encoder = %self.config.encoder_urls[group.encoder],
                        items = group.items.len(),
                        %error,
                        "gRPC EPD encoder call failed; PD computes its items"
                    );
                }
            }
        }

        let assembled = assemble(
            &prompt,
            &items,
            marker_ids,
            positions.as_deref(),
            &outcomes,
            handles,
        );
        let exact_prompt_tokens = assembled.media.routing_token_ids().map(<[u32]>::len);
        prepared.set_media(assembled.media);
        if let Some(pending) = pending.as_mut() {
            pending.retain(assembled.used_transfer_ids);
        }
        tracing::info!(
            %request_id,
            transport = "grpc",
            items = items.len(),
            encoder_calls = groups.len(),
            failed_calls,
            // reported: PD loads these from the EC; featured: of those, the
            // ones PD also does not preprocess.
            reported = assembled.reported,
            featured = assembled.featured,
            marker_prompt_tokens = prompt.len(),
            exact_prompt_tokens,
            encode_ms = started.elapsed().as_secs_f64() * 1000.0,
            "EPD encoder stage complete"
        );
        Ok(pending)
    }
}

/// Reorder to the renderer's placeholder order; parts it dropped have no
/// marker and are not encoded. `None` keeps request order.
fn place_items(items: Vec<Item>, order: Option<&[MediaPartSource]>) -> Result<Vec<Item>, EpdError> {
    let Some(order) = order else {
        return Ok(items);
    };
    let mut by_source: HashMap<(usize, usize), Item> = items
        .into_iter()
        .map(|item| ((item.part.message_index, item.part.content_index), item))
        .collect();
    order
        .iter()
        .map(|source| {
            by_source
                .remove(&(source.message_index, source.content_part_index))
                .ok_or_else(|| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "Renderer media order names an unknown media part".into(),
                    )
                })
        })
        .collect()
}

/// The request's text plus this group's markers. Other groups' markers are
/// dropped so placeholders still match the media on the call, while the
/// text length that sets the vision-token budget stays that of the chat.
fn encoder_budget_prompt(
    prompt: &[u32],
    markers: &[Vec<u32>],
    positions: &[usize],
    group: &[usize],
) -> Vec<u32> {
    let keep: HashSet<usize> = group.iter().copied().collect();
    let mut out = Vec::with_capacity(prompt.len());
    let mut cursor = 0;
    for (index, marker) in markers.iter().enumerate() {
        let at = positions[index];
        if at < cursor {
            return group
                .iter()
                .flat_map(|&index| markers[index].iter().copied())
                .collect();
        }
        out.extend_from_slice(&prompt[cursor..at]);
        if keep.contains(&index) {
            out.extend_from_slice(marker);
        }
        cursor = at + marker.len();
    }
    out.extend_from_slice(&prompt[cursor..]);
    out
}

/// Start of each item's marker in `prompt`. Items of one modality take that
/// modality's markers left to right, as the worker expands them.
fn marker_positions(prompt: &[u32], markers: &[Vec<u32>]) -> Result<Vec<usize>, String> {
    let mut lanes: Vec<(&[u32], VecDeque<usize>)> = Vec::new();
    for (index, marker) in markers.iter().enumerate() {
        if marker.is_empty() {
            return Err("empty placeholder marker".into());
        }
        match lanes
            .iter_mut()
            .find(|(lane, _)| *lane == marker.as_slice())
        {
            Some((_, indices)) => indices.push_back(index),
            None => lanes.push((marker, VecDeque::from([index]))),
        }
    }
    let mut positions = vec![0; markers.len()];
    let mut cursor = 0;
    while cursor < prompt.len() {
        let Some((marker, indices)) = lanes
            .iter_mut()
            .find(|(marker, _)| prompt[cursor..].starts_with(marker))
        else {
            cursor += 1;
            continue;
        };
        let index = indices
            .pop_front()
            .ok_or("prompt has more media placeholders than media items")?;
        positions[index] = cursor;
        cursor += marker.len();
    }
    if lanes.iter().any(|(_, indices)| !indices.is_empty()) {
        return Err("prompt has fewer media placeholders than media items".into());
    }
    let mut sorted = positions.clone();
    sorted.sort_unstable();
    if sorted != positions {
        return Err("media placeholders are not in placeholder order".into());
    }
    Ok(positions)
}

#[derive(Debug)]
struct Assembled {
    media: GrpcMedia,
    used_transfer_ids: Vec<String>,
    reported: usize,
    featured: usize,
}

/// PD's media and prompt (`splice_media`), plus the EC handles when every
/// item is featured. A mixed raw request that still carries them makes a
/// Mooncake consumer wait for a push and fail instead of encoding the raw
/// items locally, so that fallback omits them and its pushes are cancelled.
fn assemble(
    prompt: &[u32],
    items: &[Item],
    markers: &[Vec<u32>],
    positions: Option<&[usize]>,
    outcomes: &[Option<Published>],
    handles: Map<String, Value>,
) -> Assembled {
    let parts: Vec<&MediaPart> = items.iter().map(|item| &item.part).collect();
    let spliced = splice_media(prompt, &parts, markers, positions, outcomes);
    let mut assembled = Assembled {
        media: spliced.media,
        used_transfer_ids: Vec::new(),
        reported: 0,
        featured: spliced.featured,
    };
    if !spliced.all_featured || items.is_empty() {
        return assembled;
    }
    let mut ec_items = Vec::with_capacity(items.len());
    let mut used_handles = Map::new();
    for (item, outcome) in items.iter().zip(outcomes) {
        let Some(published) = outcome else {
            continue;
        };
        ec_items.push(ec_item(&published.identifier, &item.transfer_id));
        if let Some(handle) = handles.get(&published.identifier) {
            used_handles.insert(published.identifier.clone(), handle.clone());
        }
        assembled.used_transfer_ids.push(item.transfer_id.clone());
    }
    assembled.reported = ec_items.len();
    used_handles.insert("ec_items".into(), Value::Array(ec_items));
    assembled.media = assembled
        .media
        .with_ec_transfer_params(Value::Object(used_handles));
    assembled
}

static MISSING_MARKER: AtomicBool = AtomicBool::new(false);
static MARKERS_NOT_FOUND: AtomicBool = AtomicBool::new(false);

/// Model and template conditions do not change between requests, so warn once
/// and keep later requests at debug.
fn warn_once(flag: &AtomicBool, request_id: &str, message: &str) {
    if flag.swap(true, Ordering::Relaxed) {
        tracing::debug!(%request_id, "{message}");
    } else {
        tracing::warn!(%request_id, "{message}");
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
