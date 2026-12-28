//! The gRPC EPD worker contract: the encoder call, and the media PD gets
//! from its replies, on vLLM's token-level handoff
//! (`ResponseOptions.prompt_media`, `PromptInfo.media`). Which encoder
//! encodes which item, Mooncake transfers and the fan-out belong to the
//! router's encoder stage (`routers::http::epd`).
//!
//! An encoder gets a prompt of bare placeholder markers, one per item, and
//! returns one feature per item (range in the expanded prompt, and the
//! CPU-side kwargs bytes) plus its `ec_transfer_params`. When every item
//! comes back with an expansion and kwargs, PD gets those features at the
//! spliced offsets and does not preprocess the media; the kwargs bytes are
//! forwarded as the encoder sent them. vLLM refuses raw media mixed with
//! features, so one item that cannot be featured sends every item raw.

use axum::http::StatusCode;
use serde_json::{Map, Value};

use super::frontend::GrpcMedia;
use super::grpc::{grpc_status_code, GrpcEngineBackend};
use super::pb;
use crate::protocols::media::{media_part_kind, MediaModality, MediaPartKind};
use crate::protocols::spec::ChatCompletionRequest;

/// One media part, as the worker takes it raw: source and caller uuid.
#[derive(Clone, Debug)]
pub struct MediaPart {
    pub message_index: usize,
    pub content_index: usize,
    pub modality: MediaModality,
    raw: pb::MediaItem,
}

impl MediaPart {
    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn test_url(modality: MediaModality, uuid: &str) -> Self {
        Self {
            message_index: 0,
            content_index: 0,
            modality,
            raw: pb::MediaItem {
                modality: proto_modality(modality) as i32,
                source: Some(pb::media_item::Source::Url(format!("http://x/{uuid}"))),
                uuid: uuid.into(),
                ..Default::default()
            },
        }
    }

    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn raw(&self) -> &pb::MediaItem {
        &self.raw
    }
}

fn proto_modality(modality: MediaModality) -> pb::Modality {
    match modality {
        MediaModality::Image => pb::Modality::Image,
        MediaModality::Audio => pb::Modality::Audio,
        MediaModality::Video => pb::Modality::Video,
    }
}

/// Media parts in request order. Only a caller's uuid is forwarded. An error
/// is the client's: the part has no gRPC EPD form.
pub fn collect_media_parts(body: &Value) -> Result<Vec<MediaPart>, String> {
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .ok_or("messages must be an array")?;
    let mut parts = Vec::new();
    for (message_index, message) in messages.iter().enumerate() {
        let Some(content) = message.get("content").and_then(Value::as_array) else {
            continue;
        };
        for (content_index, part) in content.iter().enumerate() {
            let Some(kind) = media_part_kind(part) else {
                continue;
            };
            let name = kind.type_name();
            let source = match kind {
                MediaPartKind::ImageUrl | MediaPartKind::VideoUrl | MediaPartKind::AudioUrl => {
                    let url = part[name]["url"]
                        .as_str()
                        .filter(|url| !url.is_empty())
                        .ok_or_else(|| format!("{name}.url must be a nonempty string"))?;
                    media_source(name, url)?
                }
                MediaPartKind::InputAudio => {
                    let data = part
                        .pointer("/input_audio/data")
                        .and_then(Value::as_str)
                        .filter(|data| !data.is_empty())
                        .ok_or("input_audio content part is missing data")?;
                    let format = part
                        .pointer("/input_audio/format")
                        .and_then(Value::as_str)
                        .unwrap_or("wav");
                    pb::media_item::Source::DataUri(format!("data:audio/{format};base64,{data}"))
                }
                MediaPartKind::ImageEmbeds
                | MediaPartKind::VideoEmbeds
                | MediaPartKind::AudioEmbeds => {
                    return Err(format!("{name} is not supported by experimental gRPC EPD"));
                }
            };
            if part
                .pointer("/image_url/detail")
                .and_then(Value::as_str)
                .is_some_and(|detail| detail != "auto")
            {
                return Err("image_url.detail is not supported by gRPC EPD".into());
            }
            if part
                .pointer("/video_url/num_frames")
                .is_some_and(|value| !value.is_null())
            {
                return Err("video.num_frames is not supported by gRPC EPD".into());
            }
            parts.push(MediaPart {
                message_index,
                content_index,
                modality: kind.modality(),
                raw: pb::MediaItem {
                    modality: proto_modality(kind.modality()) as i32,
                    source: Some(source),
                    uuid: part
                        .get("uuid")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                    ..Default::default()
                },
            });
        }
    }
    Ok(parts)
}

fn media_source(kind: &str, url: &str) -> Result<pb::media_item::Source, String> {
    if url.starts_with("data:") {
        Ok(pb::media_item::Source::DataUri(url.to_string()))
    } else if ["http://", "https://", "file:"]
        .iter()
        .any(|scheme| url.starts_with(scheme))
    {
        // The encoder applies --allowed-media-domains and
        // --allowed-local-media-path.
        Ok(pb::media_item::Source::Url(url.to_string()))
    } else {
        Err(format!(
            "{kind}.url must be an http(s), file or data URL on gRPC"
        ))
    }
}

/// Request-wide fields every encoder call of one request carries.
#[derive(Clone, Debug)]
pub struct EncoderOptions {
    model: String,
    media_io_kwargs: Option<prost_types::Struct>,
    priority: i32,
    session_id: Option<String>,
}

impl EncoderOptions {
    /// Only `video.fps` can be expressed in `media_io_kwargs`.
    /// `mm_processor_kwargs`, `video.num_frames`, and per-item options have
    /// no field on this proto, so they are rejected rather than dropped. An
    /// error is the client's.
    pub fn from_request(request: &ChatCompletionRequest) -> Result<Self, String> {
        if request
            .other
            .get("mm_processor_kwargs")
            .is_some_and(|value| !value.is_null())
        {
            return Err("mm_processor_kwargs is not supported by gRPC EPD".into());
        }
        let media_io_kwargs = match request.other.get("media_io_kwargs") {
            None | Some(Value::Null) => None,
            Some(value) => {
                let video = value.get("video");
                let fps_only = value.as_object().is_some_and(|object| object.len() == 1)
                    && video.is_some_and(|video| {
                        video
                            .as_object()
                            .is_some_and(|video| video.len() == 1 && video.contains_key("fps"))
                    });
                if !fps_only {
                    return Err("gRPC EPD media_io_kwargs accepts only video.fps".into());
                }
                super::convert::other_struct(request, "media_io_kwargs")?
            }
        };
        Ok(Self {
            model: request.model.clone().unwrap_or_default(),
            media_io_kwargs,
            priority: request
                .other
                .get("priority")
                .and_then(Value::as_i64)
                .and_then(|priority| i32::try_from(priority).ok())
                .unwrap_or(0),
            session_id: request
                .session_params
                .as_ref()
                .and_then(|params| params.get("session_id"))
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
                .map(str::to_string),
        })
    }
}

/// One encoder call: a group of a request's media parts.
pub struct EncoderCall<'a> {
    pub engine_request_id: String,
    /// Each part's template marker, concatenated in part order.
    pub marker_ids: Vec<u32>,
    pub parts: Vec<&'a MediaPart>,
    /// Where the encoder pushes the embeddings (Mooncake); sent as its
    /// `ec_transfer_params`.
    pub ec_transfer_params: Option<Map<String, Value>>,
}

/// What an encoder reported for one item.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Published {
    /// Encoder-cache key, which `ec_transfer_params` entries are keyed by.
    pub identifier: String,
    pub mm_hash: String,
    /// The item's expansion, when the encoder's ranges tile its prompt.
    pub tokens: Option<Vec<u32>>,
    pub is_embed: Vec<bool>,
    /// The encoder's CPU-side kwargs, forwarded unchanged. `None` means the
    /// worker has to preprocess.
    pub kwargs: Option<Vec<u8>>,
}

/// One call's outcome, in call part order. `None` parts were not published,
/// so PD computes them.
#[derive(Debug)]
pub struct EncoderReply {
    pub items: Vec<Option<Published>>,
    pub ec_transfer_params: Map<String, Value>,
}

#[derive(Debug)]
pub enum EncoderError {
    /// The encoder's verdict on the request itself: PD computing the items
    /// would fail the same way.
    Rejected { status: StatusCode, message: String },
    /// The encoder failed or could not be reached; PD computes its items.
    Failed(String),
}

impl std::fmt::Display for EncoderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Rejected { message, .. } | Self::Failed(message) => f.write_str(message),
        }
    }
}

pub(super) async fn encode(
    grpc: &GrpcEngineBackend,
    encoder_url: &str,
    options: &EncoderOptions,
    call: EncoderCall<'_>,
) -> Result<EncoderReply, EncoderError> {
    let items = call.parts.len();
    let request = encoder_request(options, call).map_err(EncoderError::Failed)?;
    match grpc.generate(encoder_url, request).await {
        Ok(reply) => split_reply(&reply, items).map_err(EncoderError::Failed),
        Err(Ok(status)) if rejects_request(&status) => Err(EncoderError::Rejected {
            status: grpc_status_code(&status),
            message: format!("Encoder rejected the request: {}", status.message()),
        }),
        Err(Ok(status)) => Err(EncoderError::Failed(format!(
            "{:?}: {}",
            status.code(),
            status.message()
        ))),
        Err(Err(error)) => Err(EncoderError::Failed(error)),
    }
}

/// Codes that blame the request, not the encoder.
fn rejects_request(status: &tonic::Status) -> bool {
    matches!(
        status.code(),
        tonic::Code::InvalidArgument | tonic::Code::OutOfRange | tonic::Code::FailedPrecondition
    )
}

/// A prompt of the items' bare markers, one output token, prompt ids and
/// placeholder ranges returned: the encoder needs the media, not the chat.
fn encoder_request(
    options: &EncoderOptions,
    call: EncoderCall<'_>,
) -> Result<pb::GenerateRequest, String> {
    let mut generate = pb::GenerateRequest {
        request_id: call.engine_request_id,
        model: options.model.clone(),
        prompt: Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
            ids: call.marker_ids,
        })),
        media: call.parts.iter().map(|part| part.raw.clone()).collect(),
        media_io_kwargs: options.media_io_kwargs.clone(),
        response: Some(pb::ResponseOptions {
            prompt_token_ids: true,
            prompt_media: true,
            ..Default::default()
        }),
        stopping: Some(pb::StoppingCriteria {
            max_new_tokens: 1,
            ..Default::default()
        }),
        priority: options.priority,
        session_id: options.session_id.clone(),
        ..Default::default()
    };
    if let Some(params) = call.ec_transfer_params {
        super::convert::set_ec_transfer_params(&mut generate, &Value::Object(params))?;
    }
    Ok(generate)
}

/// Split one encoder reply over its `items` items. Features come back in
/// `PromptInfo.media`, one per item, ordered by offset after sorting. An item
/// whose kwargs the encoder omitted cannot skip preprocessing. Neither can one
/// whose embedding the producer could not keep: its handle says `unavailable`,
/// and a consumer given only metadata would have nothing to load.
///
/// The RPC also succeeds for an aborted request, whose reply can still describe
/// the prompt. Its embeddings may never have been sent, so nothing in it counts.
fn split_reply(reply: &pb::GenerateResponse, items: usize) -> Result<EncoderReply, String> {
    let aborted = reply
        .outputs
        .as_ref()
        .and_then(|outputs| outputs.finish_info.as_ref())
        .is_some_and(|finish| {
            finish.finish_reason == pb::finish_info::FinishReason::Aborted as i32
        });
    if aborted {
        return Err("encoder request finished aborted".into());
    }
    let prompt = reply
        .prompt_info
        .as_ref()
        .ok_or("encoder response has no prompt info")?;
    let mut spans: Vec<&pb::PreprocessedMediaFeatures> = Vec::with_capacity(prompt.media.len());
    for item in &prompt.media {
        match &item.source {
            Some(pb::media_item::Source::Features(feature)) => spans.push(feature),
            _ => return Err("encoder media item is not a feature".into()),
        }
    }
    spans.sort_by_key(|feature| feature.offset);
    if spans.len() != items {
        return Err(format!(
            "encoder returned {} media features for {items} items",
            spans.len()
        ));
    }
    // A marker-only prompt expands into exactly its items' ranges.
    let mut cursor = 0u64;
    let tiles = spans.iter().all(|feature| {
        let starts_here = feature.offset == cursor && feature.length > 0;
        cursor = feature.offset.saturating_add(feature.length);
        starts_here
    }) && cursor == prompt.token_ids.len() as u64;
    let ec_transfer_params = reply
        .outputs
        .as_ref()
        .and_then(|outputs| outputs.finish_info.as_ref())
        .map(|finish| {
            super::convert::finish_transfer_object(
                finish.ec_transfer_params_json.as_deref(),
                finish.ec_transfer_params.as_ref(),
            )
        })
        .unwrap_or_default();
    let items = spans
        .iter()
        .map(|feature| {
            let identifier = if feature.identifier.is_empty() {
                feature.mm_hash.clone().unwrap_or_default()
            } else {
                feature.identifier.clone()
            };
            if identifier.is_empty() {
                return None;
            }
            let unavailable = ec_transfer_params
                .get(&identifier)
                .and_then(|handle| handle.get("unavailable"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let tokens = if tiles {
                let start = feature.offset as usize;
                let end = start + feature.length as usize;
                prompt.token_ids.get(start..end).map(|ids| ids.to_vec())
            } else {
                None
            };
            Some(Published {
                tokens,
                is_embed: feature.is_embed.clone(),
                mm_hash: feature
                    .mm_hash
                    .clone()
                    .filter(|hash| !hash.is_empty())
                    .unwrap_or_else(|| identifier.clone()),
                identifier,
                kwargs: feature.kwargs.clone().filter(|_| !unavailable),
            })
        })
        .collect();
    Ok(EncoderReply {
        items,
        ec_transfer_params,
    })
}

/// PD's media and prompt, spliced from the encoders' outcomes.
#[derive(Debug)]
pub struct Spliced {
    /// Without `ec_transfer_params`; those are the stage's to attach.
    pub media: GrpcMedia,
    /// PD gets features for every part, so it loads them all from the EC
    /// connector. Otherwise every part goes raw.
    pub all_featured: bool,
    pub featured: usize,
}

/// Every part with kwargs and a known expansion becomes that expansion plus
/// the encoder's kwargs, at `positions` (each part's marker in `prompt`;
/// `None` when PD's markers could not be located). vLLM rejects raw media
/// mixed with features, so any part that cannot be featured sends every part
/// raw; the expanded prompt is then kept for routing only.
pub fn splice_media(
    prompt: &[u32],
    parts: &[&MediaPart],
    markers: &[Vec<u32>],
    positions: Option<&[usize]>,
    outcomes: &[Option<Published>],
) -> Spliced {
    let all_featured = positions.is_some()
        && outcomes.iter().all(|outcome| {
            outcome
                .as_ref()
                .is_some_and(|published| published.tokens.is_some() && published.kwargs.is_some())
        });
    let mut media = GrpcMedia::default();
    if !all_featured {
        media.items = parts.iter().map(|part| part.raw.clone()).collect();
        let routing_known = outcomes.iter().all(|outcome| {
            outcome
                .as_ref()
                .is_some_and(|published| published.tokens.is_some())
        });
        if let (true, Some(positions)) = (routing_known, positions) {
            let mut routing = Vec::with_capacity(prompt.len());
            let mut cursor = 0;
            for (index, marker) in markers.iter().enumerate() {
                let at = positions[index];
                routing.extend_from_slice(&prompt[cursor..at]);
                let tokens = outcomes[index]
                    .as_ref()
                    .and_then(|published| published.tokens.as_deref())
                    .expect("routing_known items expand");
                routing.extend_from_slice(tokens);
                cursor = at + marker.len();
            }
            routing.extend_from_slice(&prompt[cursor..]);
            media.routing_token_ids = Some(routing.into());
        }
        return Spliced {
            media,
            all_featured,
            featured: 0,
        };
    }

    let positions = positions.expect("featured items were placed");
    let mut expanded = Vec::with_capacity(prompt.len());
    let mut cursor = 0;
    for (index, part) in parts.iter().enumerate() {
        let (at, marker) = (positions[index], &markers[index]);
        expanded.extend_from_slice(&prompt[cursor..at]);
        cursor = at + marker.len();
        let published = outcomes[index]
            .as_ref()
            .expect("featured items are published");
        let tokens = published.tokens.as_deref().expect("featured items expand");
        media.items.push(pb::MediaItem {
            modality: part.raw.modality,
            source: Some(pb::media_item::Source::Features(
                pb::PreprocessedMediaFeatures {
                    kwargs: published.kwargs.clone(),
                    identifier: published.identifier.clone(),
                    offset: expanded.len() as u64,
                    length: tokens.len() as u64,
                    mm_hash: Some(published.mm_hash.clone()),
                    is_embed: published.is_embed.clone(),
                },
            )),
            ..Default::default()
        });
        expanded.extend_from_slice(tokens);
    }
    expanded.extend_from_slice(&prompt[cursor..]);
    media.prompt_token_ids = Some(expanded.clone().into());
    media.routing_token_ids = Some(expanded.into());
    Spliced {
        featured: parts.len(),
        media,
        all_featured,
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
