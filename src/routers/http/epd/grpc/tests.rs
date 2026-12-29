#![cfg(all(test, feature = "cpu", feature = "ready"))]

use super::*;
use crate::backend::pb;
use crate::backend::pb::inference_server::{Inference, InferenceServer};
use crate::config::EpdConfig;
use crate::protocols::media::MediaModality;
use crate::protocols::spec::ChatCompletionRequest;
use serde_json::json;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

// Marker ids: 1 = image pad, 2 = video pad; 50.. are text.
const IMAGE: u32 = 1;
const VIDEO: u32 = 2;

fn item(modality: MediaModality, uuid: &str) -> Item {
    Item {
        part: MediaPart::test_url(modality, uuid),
        transfer_id: format!("t-{uuid}"),
    }
}

fn published(id: &str, tokens: Option<Vec<u32>>, kwargs: Option<&[u8]>) -> Option<Published> {
    Some(Published {
        identifier: id.into(),
        mm_hash: format!("h-{id}"),
        tokens,
        is_embed: Vec::new(),
        kwargs: kwargs.map(|kwargs| kwargs.to_vec()),
    })
}

fn features(media: &pb::MediaItem) -> &pb::PreprocessedMediaFeatures {
    match &media.source {
        Some(pb::media_item::Source::Features(features)) => features,
        other => panic!("expected features, got {other:?}"),
    }
}

fn encoded(prepared: &PreparedRequest) -> &GrpcMedia {
    match prepared.media() {
        Some(MediaState::Encoded(media)) => media,
        other => panic!("expected encoded media, got {other:?}"),
    }
}

#[test]
fn renderer_order_reorders_drops_and_rejects_unknown_parts() {
    let mut items = vec![
        item(MediaModality::Image, "a"),
        item(MediaModality::Video, "v"),
    ];
    items[1].part.content_index = 3;
    let order = [
        MediaPartSource {
            message_index: 0,
            content_part_index: 3,
        },
        MediaPartSource {
            message_index: 0,
            content_part_index: 0,
        },
    ];
    let placed = place_items(items.clone(), Some(&order)).unwrap();
    assert_eq!(placed[0].part.raw().uuid, "v");
    assert_eq!(placed[1].part.raw().uuid, "a");
    assert_eq!(
        place_items(items.clone(), Some(&order[..1])).unwrap().len(),
        1
    );
    let unknown = [MediaPartSource {
        message_index: 0,
        content_part_index: 1,
    }];
    assert!(place_items(items, Some(&unknown)).is_err());
}

#[test]
fn markers_fill_per_modality_lanes_left_to_right() {
    let markers = [vec![IMAGE], vec![VIDEO], vec![IMAGE]];
    assert_eq!(
        marker_positions(&[50, IMAGE, 51, VIDEO, IMAGE, 52], &markers).unwrap(),
        [1, 3, 4]
    );
    // Multi-token markers match as a unit.
    assert_eq!(
        marker_positions(&[50, 7, 8, 51, 7, 8], &[vec![7, 8], vec![7, 8]]).unwrap(),
        [1, 4]
    );
    for (prompt, error) in [
        (&[IMAGE, VIDEO][..], "fewer"),
        (&[IMAGE, VIDEO, IMAGE, IMAGE][..], "more"),
        // The renderer listed the video first, the template put it second.
        (&[IMAGE, IMAGE, VIDEO][..], "order"),
    ] {
        let message = marker_positions(prompt, &markers).unwrap_err();
        assert!(message.contains(error), "{message}");
    }
}

#[test]
fn featured_items_splice_the_expanded_prompt() {
    // [text, image a, text, video v, text, image b]
    let prompt = [50, IMAGE, 51, VIDEO, 52, IMAGE];
    let items = [
        item(MediaModality::Image, "a"),
        item(MediaModality::Video, "v"),
        item(MediaModality::Image, "b"),
    ];
    let markers = [vec![IMAGE], vec![VIDEO], vec![IMAGE]];
    let positions = marker_positions(&prompt, &markers).unwrap();
    let outcomes = [
        published("a", Some(vec![IMAGE; 4]), Some(b"grid-a")),
        published("v", Some(vec![60, VIDEO, VIDEO, 61]), Some(b"grid-v")),
        published("b", Some(vec![IMAGE; 2]), Some(b"grid-b")),
    ];
    let handles = json!({"a": {"peer": 1}, "v": {"peer": 2}, "b": {"peer": 3}, "x": {}});
    let assembled = assemble(
        &prompt,
        &items,
        &markers,
        Some(&positions),
        &outcomes,
        handles.as_object().unwrap().clone(),
    );
    let expanded = [
        50, IMAGE, IMAGE, IMAGE, IMAGE, 51, 60, VIDEO, VIDEO, 61, 52, IMAGE, IMAGE,
    ];
    assert_eq!(assembled.media.prompt_token_ids().unwrap(), expanded);
    assert_eq!(assembled.media.routing_token_ids().unwrap(), expanded);
    let a = features(&assembled.media.items()[0]);
    assert_eq!((a.offset, a.length), (1, 4));
    assert_eq!(a.kwargs.as_deref(), Some(b"grid-a".as_slice()));
    assert_eq!(a.mm_hash.as_deref(), Some("h-a"));
    assert_eq!(features(&assembled.media.items()[1]).offset, 6);
    assert_eq!(
        features(&assembled.media.items()[1]).kwargs.as_deref(),
        Some(b"grid-v".as_slice())
    );
    assert_eq!(features(&assembled.media.items()[2]).offset, 11);
    assert_eq!((assembled.reported, assembled.featured), (3, 3));
    let params = assembled.media.ec_transfer_params().unwrap();
    assert_eq!(
        params["ec_items"],
        json!([
            {"mm_hash": "a", "transfer_id": "t-a"},
            {"mm_hash": "v", "transfer_id": "t-v"},
            {"mm_hash": "b", "transfer_id": "t-b"},
        ])
    );
    assert_eq!(params["v"], json!({"peer": 2}));
    assert!(params.get("x").is_none());
    assert_eq!(assembled.used_transfer_ids, ["t-a", "t-v", "t-b"]);

    // One item without kwargs cannot sit beside features, so every item is raw.
    let mixed = [
        published("a", Some(vec![IMAGE; 4]), Some(b"grid-a")),
        published("v", Some(vec![60, VIDEO, VIDEO, 61]), None),
        published("b", Some(vec![IMAGE; 2]), Some(b"grid-b")),
    ];
    let assembled = assemble(
        &prompt,
        &items,
        &markers,
        Some(&positions),
        &mixed,
        Map::new(),
    );
    assert_eq!(assembled.featured, 0);
    assert!(assembled.media.prompt_token_ids().is_none());
    assert_eq!(assembled.media.routing_token_ids().unwrap(), expanded);
    assert!(assembled
        .media
        .items()
        .iter()
        .all(|media| matches!(media.source, Some(pb::media_item::Source::Url(_)))));
    assert!(assembled.media.ec_transfer_params().is_none());
    assert!(assembled.used_transfer_ids.is_empty());
}

#[test]
fn failed_items_stay_raw_without_transfer_and_hide_the_exact_prompt() {
    let prompt = [50, IMAGE, IMAGE];
    let items = [
        item(MediaModality::Image, "a"),
        item(MediaModality::Image, "b"),
    ];
    let markers = [vec![IMAGE], vec![IMAGE]];
    let outcomes = [published("a", Some(vec![IMAGE; 4]), Some(b"grid")), None];
    let assembled = assemble(
        &prompt,
        &items,
        &markers,
        Some(&[1, 2]),
        &outcomes,
        Map::new(),
    );
    assert!(assembled.media.prompt_token_ids().is_none());
    assert!(assembled.media.routing_token_ids().is_none());
    assert!(assembled
        .media
        .items()
        .iter()
        .all(|media| matches!(media.source, Some(pb::media_item::Source::Url(_)))));
    assert!(assembled.media.ec_transfer_params().is_none());
    assert!(assembled.used_transfer_ids.is_empty());
    assert_eq!(assembled.reported, 0);

    let nothing = assemble(
        &prompt,
        &items,
        &markers,
        Some(&[1, 2]),
        &[None, None],
        Map::new(),
    );
    assert!(
        nothing.media.ec_transfer_params().is_none() && nothing.media.prompt_token_ids().is_none()
    );
    assert!(nothing
        .media
        .items()
        .iter()
        .all(|media| matches!(media.source, Some(pb::media_item::Source::Url(_)))));
}

#[test]
fn unplaceable_raw_items_send_every_item_raw() {
    let items = [
        item(MediaModality::Image, "a"),
        item(MediaModality::Video, "v"),
    ];
    let outcomes = [published("a", Some(vec![IMAGE; 4]), Some(b"grid")), None];
    // A raw item behind a two-token marker cannot ride next to features.
    let markers = [vec![IMAGE], vec![8, 9]];
    let assembled = assemble(
        &[IMAGE, 8, 9],
        &items,
        &markers,
        Some(&[0, 1]),
        &outcomes,
        Map::new(),
    );
    assert_eq!(assembled.featured, 0);
    assert!(assembled.media.prompt_token_ids().is_none());
    assert!(assembled
        .media
        .items()
        .iter()
        .all(|media| matches!(media.source, Some(pb::media_item::Source::Url(_)))));
    assert_eq!(assembled.reported, 0);
    assert!(assembled.media.ec_transfer_params().is_none());
    assert!(assembled.used_transfer_ids.is_empty());

    // Markers missing from PD's prompt: raw, and the handles stay off so a
    // Mooncake consumer encodes locally instead of waiting for a push.
    let markers = [vec![IMAGE], vec![VIDEO]];
    let assembled = assemble(&[50], &items, &markers, None, &outcomes, Map::new());
    assert_eq!(assembled.featured, 0);
    assert!(assembled.media.routing_token_ids().is_none());
    assert_eq!(assembled.media.items()[0], *items[0].part.raw());
    assert!(assembled.media.ec_transfer_params().is_none());
    assert!(assembled.used_transfer_ids.is_empty());
}

/// Encoder that expands each marker into `expansion` pads and reports
/// whatever `mode` says.
#[derive(Clone)]
struct MockEncoder {
    mode: &'static str,
    seen: Arc<Mutex<Vec<pb::GenerateRequest>>>,
    started: Option<Arc<tokio::sync::Notify>>,
    cancelled: Option<Arc<AtomicBool>>,
}

struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

const EXPANSION: usize = 3;

#[tonic::async_trait]
impl Inference for MockEncoder {
    type GenerateStreamStream = std::pin::Pin<
        Box<dyn futures_util::Stream<Item = Result<pb::GenerateResponse, tonic::Status>> + Send>,
    >;

    async fn generate(
        &self,
        request: tonic::Request<pb::GenerateRequest>,
    ) -> Result<tonic::Response<pb::GenerateResponse>, tonic::Status> {
        let request = request.into_inner();
        self.seen.lock().unwrap().push(request.clone());
        match self.mode {
            "invalid" => {
                if let Some(started) = &self.started {
                    started.notified().await;
                }
                return Err(tonic::Status::invalid_argument("bad image"));
            }
            "unavailable" => return Err(tonic::Status::unavailable("loading")),
            "slow" => {
                let _mark = CancelOnDrop(self.cancelled.clone().expect("slow gate"));
                if let Some(started) = &self.started {
                    started.notify_one();
                }
                tokio::time::sleep(Duration::from_secs(30)).await;
                return Err(tonic::Status::cancelled("slow encoder dropped"));
            }
            _ => {}
        }
        let Some(pb::generate_request::Prompt::TokenIds(prompt)) = request.prompt else {
            return Err(tonic::Status::invalid_argument("token ids required"));
        };
        let mut token_ids = Vec::new();
        let mut media_out = Vec::new();
        let mut params = Map::new();
        let mut media = request.media.iter();
        for &tok in &prompt.ids {
            let expand = (tok == IMAGE || tok == VIDEO)
                .then(|| media.next())
                .flatten();
            let Some(media) = expand else {
                token_ids.push(tok);
                continue;
            };
            let identifier = if media.uuid.is_empty() {
                let Some(pb::media_item::Source::Url(url)) = &media.source else {
                    unreachable!()
                };
                format!("hash-{url}")
            } else {
                media.uuid.clone()
            };
            media_out.push(pb::MediaItem {
                modality: media.modality,
                source: Some(pb::media_item::Source::Features(
                    pb::PreprocessedMediaFeatures {
                        kwargs: Some(b"grid".to_vec()),
                        identifier: identifier.clone(),
                        offset: token_ids.len() as u64,
                        length: EXPANSION as u64,
                        mm_hash: Some(format!("mm-{identifier}")),
                        ..Default::default()
                    },
                )),
                ..Default::default()
            });
            token_ids.extend(std::iter::repeat_n(tok, EXPANSION));
            let index = media_out.len() - 1;
            let entry = params.entry(identifier).or_insert_with(
                || json!({"metadata": {"image_grid_thw": [1, 2, 6]}, "item_indices": []}),
            );
            entry["item_indices"]
                .as_array_mut()
                .unwrap()
                .push(json!(index));
        }
        Ok(tonic::Response::new(pb::GenerateResponse {
            prefill_progress: None,
            prompt_info: Some(pb::PromptInfo {
                token_ids,
                media: media_out,
                ..Default::default()
            }),
            outputs: Some(pb::SequenceOutput {
                finish_info: Some(pb::FinishInfo {
                    ec_transfer_params: crate::backend::convert::json_to_proto_struct(
                        &Value::Object(params),
                    )
                    .ok(),
                    ..Default::default()
                }),
                ..Default::default()
            }),
        }))
    }

    async fn generate_stream(
        &self,
        _request: tonic::Request<pb::GenerateRequest>,
    ) -> Result<tonic::Response<Self::GenerateStreamStream>, tonic::Status> {
        Err(tonic::Status::unimplemented("encoders are called unary"))
    }
}

async fn spawn_encoder(mode: &'static str) -> (String, Arc<Mutex<Vec<pb::GenerateRequest>>>) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("grpc://{}", listener.local_addr().unwrap());
    let service = InferenceServer::new(MockEncoder {
        mode,
        seen: seen.clone(),
        started: None,
        cancelled: None,
    });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(service)
            .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener))
            .await
            .unwrap();
    });
    (url, seen)
}

fn items_of(prepared: &PreparedRequest) -> Vec<Item> {
    let body = serde_json::to_value(prepared.request.as_ref()).unwrap();
    collect_media_parts(&body)
        .unwrap()
        .into_iter()
        .map(|part| Item {
            part,
            transfer_id: new_transfer_id(),
        })
        .collect()
}

async fn prepared(prompt: Vec<u32>, body: Value) -> (EngineFrontend, PreparedRequest) {
    let frontend = EngineFrontend::new();
    frontend.pin_test_token_ids(prompt);
    let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
    let prepared = frontend.prepare_with_media(request).await.unwrap();
    (frontend, prepared)
}

fn chat() -> Value {
    json!({
        "model": "m",
        "media_io_kwargs": {"video": {"fps": 1.0}},
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "http://x/a.png"}},
            {"type": "video_url", "video_url": {"url": "http://x/v.mp4"}, "uuid": "vid"},
            {"type": "image_url", "image_url": {"url": "http://x/a.png"}},
            {"type": "text", "text": "compare"},
        ]}],
    })
}

async fn run(
    encoders: Vec<String>,
) -> (PreparedRequest, Result<Option<EcTransferGuard>, EpdError>) {
    let prompt = vec![50, IMAGE, VIDEO, IMAGE, 51];
    let (frontend, mut prepared) = prepared(prompt, chat()).await;
    let stage = EncoderStage::new(EpdConfig {
        encoder_urls: encoders,
        consumer_zmq_addrs: Default::default(),
    });
    let items = items_of(&prepared);
    let markers = [Some(vec![IMAGE]), Some(vec![VIDEO]), Some(vec![IMAGE])];
    let result = stage
        .encode_items(&frontend, &mut prepared, items, &markers, "", "req")
        .await;
    (prepared, result)
}

#[tokio::test]
async fn stage_sends_marker_prompts_and_pd_gets_metadata_only_features() {
    let (url, seen) = spawn_encoder("normal").await;
    let (prepared, result) = run(vec![url]).await;
    assert!(result.unwrap().is_none());

    let seen = seen.lock().unwrap();
    // Images [a, a] share a call; the video has its own.
    assert_eq!(seen.len(), 2);
    let images = seen.iter().find(|r| r.media.len() == 2).unwrap();
    let Some(pb::generate_request::Prompt::TokenIds(ids)) = &images.prompt else {
        panic!("token ids expected");
    };
    assert_eq!(ids.ids, [50, IMAGE, IMAGE, 51]);
    assert!(images.media.iter().all(|media| media.uuid.is_empty()));
    assert_eq!(images.stopping.as_ref().unwrap().max_new_tokens, 1);
    let response = images.response.as_ref().unwrap();
    assert!(response.prompt_token_ids && response.prompt_media);
    // A protobuf Struct stores numbers as doubles, so `1.0` comes back as `1`.
    assert_eq!(
        crate::backend::convert::proto_struct_to_json(images.media_io_kwargs.as_ref().unwrap()),
        json!({"video": {"fps": 1}})
    );
    let video = seen.iter().find(|r| r.media.len() == 1).unwrap();
    let Some(pb::generate_request::Prompt::TokenIds(ids)) = &video.prompt else {
        panic!("token ids expected");
    };
    assert_eq!(ids.ids, [50, VIDEO, 51]);
    assert_eq!(video.media[0].uuid, "vid");
    assert!(video.media_io_kwargs.is_some());

    let media = encoded(&prepared);
    let expected: Vec<u32> = [
        vec![50],
        vec![IMAGE; 3],
        vec![VIDEO; 3],
        vec![IMAGE; 3],
        vec![51],
    ]
    .concat();
    assert_eq!(media.prompt_token_ids().unwrap(), expected);
    assert_eq!(media.routing_token_ids().unwrap(), expected);
    let offsets: Vec<u64> = media.items().iter().map(|m| features(m).offset).collect();
    assert_eq!(offsets, [1, 4, 7]);
    assert_eq!(features(&media.items()[1]).identifier, "vid");
    let params = media.ec_transfer_params().unwrap();
    let hashes: Vec<&str> = params["ec_items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["mm_hash"].as_str().unwrap())
        .collect();
    assert_eq!(
        hashes,
        ["hash-http://x/a.png", "vid", "hash-http://x/a.png"]
    );

    // What dispatch sends: the spliced prompt, features and options.
    let mut proto = crate::backend::convert::chat_to_generate_request(
        &prepared.request,
        prepared.tokenized.token_ids.to_vec(),
        "r".into(),
    )
    .unwrap();
    prepared.media().unwrap().apply(&mut proto).unwrap();
    assert!(matches!(
        proto.prompt,
        Some(pb::generate_request::Prompt::TokenIds(ref ids)) if ids.ids == expected
    ));
    assert!(matches!(
        proto.kv.unwrap().ec_transfer_params_encoding,
        Some(pb::kv_cache_parameters::EcTransferParamsEncoding::EcTransferParamsJson(_))
    ));
    assert!(proto
        .media
        .iter()
        .all(|item| matches!(item.source, Some(pb::media_item::Source::Features(_)))));
}

#[tokio::test]
async fn unavailable_encoders_leave_their_items_to_pd() {
    let (down, _) = spawn_encoder("unavailable").await;
    let (up, _) = spawn_encoder("normal").await;
    // Round-robin from 0: images a and a' on encoder 0 and 0, video on 1.
    let (prepared, result) = run(vec![down, up]).await;
    assert!(result.unwrap().is_none());
    let media = encoded(&prepared);
    // One failed encoder item sends every item raw. The video was published.
    assert!(media.items().iter().all(|item| matches!(
        item.source,
        Some(pb::media_item::Source::Url(_)) | Some(pb::media_item::Source::DataUri(_))
    )));
    assert!(media.prompt_token_ids().is_none());
    assert!(media.routing_token_ids().is_none());
    assert!(media.ec_transfer_params().is_none());
}

#[tokio::test]
async fn hard_rejection_cancels_a_blocked_sibling() {
    let started = Arc::new(tokio::sync::Notify::new());
    let cancelled = Arc::new(AtomicBool::new(false));
    let spawn = |mode: &'static str, gate: bool| {
        let started = started.clone();
        let cancelled = cancelled.clone();
        async move {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("grpc://{}", listener.local_addr().unwrap());
            let service = InferenceServer::new(MockEncoder {
                mode,
                seen: Arc::new(Mutex::new(Vec::new())),
                started: Some(started),
                cancelled: gate.then_some(cancelled),
            });
            tokio::spawn(async move {
                tonic::transport::Server::builder()
                    .add_service(service)
                    .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener))
                    .await
                    .unwrap();
            });
            url
        }
    };
    // Images share encoder 0. The video is the blocked sibling on encoder 1.
    let invalid = spawn("invalid", false).await;
    let slow = spawn("slow", true).await;
    let started_at = std::time::Instant::now();
    let (_, result) = run(vec![invalid, slow]).await;
    let error = result.err().unwrap();
    assert_eq!(error.0, StatusCode::BAD_REQUEST);
    assert!(error.1.contains("bad image"));
    assert!(started_at.elapsed() < Duration::from_secs(2));
    let became_cancelled = tokio::time::timeout(Duration::from_secs(2), async {
        while !cancelled.load(Ordering::SeqCst) {
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert!(became_cancelled.is_ok());
}

#[tokio::test]
async fn encoder_rejections_fail_the_request() {
    let (url, _) = spawn_encoder("invalid").await;
    let (prepared, result) = run(vec![url]).await;
    let error = result.err().unwrap();
    assert_eq!(error.0, StatusCode::BAD_REQUEST);
    assert!(error.1.contains("bad image"));
    assert!(matches!(prepared.media(), Some(MediaState::Pending { .. })));
}

#[tokio::test]
async fn unreachable_encoders_degrade_to_raw_media() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("grpc://{}", listener.local_addr().unwrap());
    drop(listener);
    let (prepared, result) = run(vec![url]).await;
    assert!(result.unwrap().is_none());
    let media = encoded(&prepared);
    assert!(media.ec_transfer_params().is_none());
    assert!(media.prompt_token_ids().is_none());
    assert!(media
        .items()
        .iter()
        .all(|item| !matches!(item.source, Some(pb::media_item::Source::Features(_)))));
}

#[tokio::test]
async fn mooncake_pushes_to_the_selected_dp_rank() {
    let (url, seen) = spawn_encoder("normal").await;
    let stage = EncoderStage::new(EpdConfig {
        encoder_urls: vec![url],
        consumer_zmq_addrs: [
            ("grpc://p:9000@0".into(), "tcp://p:5000".into()),
            ("grpc://p:9000@1".into(), "tcp://p:5001".into()),
        ]
        .into(),
    });
    let encode = |consumer: &'static str| {
        let stage = &stage;
        async move {
            let (frontend, mut prepared) = prepared(
                vec![50, IMAGE, 51],
                json!({
                    "model": "m",
                    "messages": [{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": "http://x/a.png"}},
                    ]}],
                }),
            )
            .await;
            let items = items_of(&prepared);
            stage
                .encode_items(
                    &frontend,
                    &mut prepared,
                    items,
                    &[Some(vec![IMAGE])],
                    consumer,
                    "req",
                )
                .await
        }
    };

    let mut guard = encode("grpc://p:9000@1").await.unwrap().unwrap();
    guard.disarm();
    let sent = seen.lock().unwrap()[0].kv.clone().unwrap();
    let Some(pb::kv_cache_parameters::EcTransferParamsEncoding::EcTransferParamsJson(sent)) =
        sent.ec_transfer_params_encoding
    else {
        panic!("encoder request carries ec transfer params as JSON");
    };
    let sent: Value = serde_json::from_str(&sent).unwrap();
    assert_eq!(sent["consumer_zmq"], "tcp://p:5001");

    // The unranked URL names no replica, so it has no control address.
    let error = encode("grpc://p:9000").await.err().unwrap();
    assert_eq!(error.0, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(seen.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn caller_ec_transfer_params_are_rejected() {
    let mut body = chat();
    body["ec_transfer_params"] = json!({"ec_items": []});
    let (frontend, mut prepared) = prepared(vec![IMAGE], body).await;
    let stage = EncoderStage::new(EpdConfig {
        encoder_urls: vec!["grpc://127.0.0.1:1".into()],
        consumer_zmq_addrs: Default::default(),
    });
    let error = stage
        .prepare_grpc(&frontend, &mut prepared, "", None)
        .await
        .err()
        .unwrap();
    assert_eq!(error.0, StatusCode::BAD_REQUEST);
}
