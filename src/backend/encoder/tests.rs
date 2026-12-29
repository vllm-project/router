#![cfg(all(test, feature = "cpu", feature = "ready"))]

use super::*;
use serde_json::json;

fn published(id: &str, tokens: Option<Vec<u32>>, kwargs: Option<&[u8]>) -> Option<Published> {
    Some(Published {
        identifier: id.into(),
        mm_hash: format!("h-{id}"),
        tokens,
        is_embed: Vec::new(),
        kwargs: kwargs.map(|kwargs| kwargs.to_vec()),
    })
}

#[test]
fn parts_forward_only_caller_uuids_and_reject_embeds() {
    let body = json!({"messages": [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "http://x/a.png"}},
            {"type": "text", "text": "and"},
            {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "ogg"}},
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA"}, "uuid": "vid"},
        ]}
    ]});
    let parts = collect_media_parts(&body).unwrap();
    assert_eq!(parts.len(), 3);
    assert_eq!(
        parts
            .iter()
            .map(|part| part.raw.uuid.as_str())
            .collect::<Vec<_>>(),
        ["", "", "vid"]
    );
    assert_eq!((parts[0].message_index, parts[0].content_index), (1, 0));
    assert_eq!(parts[1].modality, MediaModality::Audio);
    assert_eq!(parts[1].raw.modality, pb::Modality::Audio as i32);
    assert!(matches!(
        &parts[1].raw.source,
        Some(pb::media_item::Source::DataUri(uri)) if uri == "data:audio/ogg;base64,AAAA"
    ));

    let detailed = json!({"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "http://x/a.png", "detail": "low"}}
    ]}]});
    assert!(collect_media_parts(&detailed).is_err());
    let frames = json!({"messages": [{"role": "user", "content": [
        {"type": "video_url", "video_url": {"url": "http://x/a.mp4", "num_frames": 8}}
    ]}]});
    let frames_err = collect_media_parts(&frames).unwrap_err();
    assert!(frames_err.contains("video.num_frames"), "{frames_err}");
    let embeds = json!({"messages": [{"role": "user", "content": [
        {"type": "image_embeds", "image_embeds": {"image_grid_thw": [1, 2, 2]}, "uuid": "u"}
    ]}]});
    assert!(collect_media_parts(&embeds)
        .unwrap_err()
        .contains("image_embeds"));
    let file = json!({"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "file:///media/x.png"}}
    ]}]});
    assert!(matches!(
        &collect_media_parts(&file).unwrap()[0].raw.source,
        Some(pb::media_item::Source::Url(url)) if url == "file:///media/x.png"
    ));
    let ftp = json!({"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "ftp://host/x.png"}}
    ]}]});
    assert!(collect_media_parts(&ftp).is_err());
}

#[test]
fn options_carry_only_what_the_proto_can_express() {
    let request = |body: Value| -> ChatCompletionRequest { serde_json::from_value(body).unwrap() };
    let options = EncoderOptions::from_request(&request(json!({
        "model": "m",
        "messages": [],
        "priority": 3,
        "media_io_kwargs": {"video": {"fps": 1.0}},
    })))
    .unwrap();
    assert_eq!(options.model, "m");
    assert_eq!(options.priority, 3);
    assert!(options.media_io_kwargs.is_some());
    for rejected in [
        json!({"messages": [], "mm_processor_kwargs": {"x": 1}}),
        json!({"messages": [], "media_io_kwargs": {"video": {"num_frames": 8}}}),
        json!({"messages": [], "media_io_kwargs": {"image": {}}}),
    ] {
        assert!(EncoderOptions::from_request(&request(rejected)).is_err());
    }
}

#[test]
fn encoder_request_keeps_the_chat_text_for_the_vision_budget() {
    let options = EncoderOptions::from_request(
        &serde_json::from_value(json!({"model": "m", "messages": []})).unwrap(),
    )
    .unwrap();
    let part = MediaPart::test_url(MediaModality::Image, "a");
    let mut push = Map::new();
    push.insert("consumer_zmq".into(), json!("tcp://p:5000"));
    let request = encoder_request(
        &options,
        EncoderCall {
            engine_request_id: "req:0:abc".into(),
            prompt_ids: vec![50, 1, 51],
            parts: vec![&part],
            ec_transfer_params: Some(push),
        },
    )
    .unwrap();
    assert_eq!(request.request_id, "req:0:abc");
    let Some(pb::generate_request::Prompt::TokenIds(ids)) = &request.prompt else {
        panic!("token ids expected");
    };
    assert_eq!(ids.ids, [50, 1, 51]);
    assert_eq!(request.media, std::slice::from_ref(&part.raw));
    assert_eq!(request.stopping.unwrap().max_new_tokens, 1);
    let response = request.response.unwrap();
    assert!(response.prompt_token_ids && response.prompt_media);
    let Some(pb::kv_cache_parameters::EcTransferParamsEncoding::EcTransferParamsJson(sent)) =
        request.kv.unwrap().ec_transfer_params_encoding
    else {
        panic!("encoder request carries ec transfer params as JSON");
    };
    assert_eq!(
        serde_json::from_str::<Value>(&sent).unwrap()["consumer_zmq"],
        "tcp://p:5000"
    );
}

#[test]
fn only_request_faults_reject_the_request() {
    for code in [
        tonic::Code::InvalidArgument,
        tonic::Code::OutOfRange,
        tonic::Code::FailedPrecondition,
    ] {
        let status = tonic::Status::new(code, "bad");
        assert!(rejects_request(&status));
        assert_eq!(grpc_status_code(&status), StatusCode::BAD_REQUEST);
    }
    for code in [
        tonic::Code::Unavailable,
        tonic::Code::Internal,
        tonic::Code::DeadlineExceeded,
    ] {
        assert!(!rejects_request(&tonic::Status::new(code, "down")));
    }
}

fn reply(
    token_ids: Vec<u32>,
    spans: &[(&str, u64, u64, Option<Vec<u8>>)],
    params: Value,
) -> pb::GenerateResponse {
    pb::GenerateResponse {
        prefill_progress: None,
        prompt_info: Some(pb::PromptInfo {
            token_ids,
            media: spans
                .iter()
                .map(|(id, offset, length, kwargs)| pb::MediaItem {
                    modality: pb::Modality::Image as i32,
                    source: Some(pb::media_item::Source::Features(
                        pb::PreprocessedMediaFeatures {
                            kwargs: kwargs.clone(),
                            identifier: (*id).into(),
                            offset: *offset,
                            length: *length,
                            mm_hash: Some(format!("h-{id}")),
                            ..Default::default()
                        },
                    )),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }),
        outputs: Some(pb::SequenceOutput {
            finish_info: Some(pb::FinishInfo {
                ec_transfer_params: crate::backend::convert::json_to_proto_struct(&params).ok(),
                ..Default::default()
            }),
            ..Default::default()
        }),
    }
}

#[test]
fn encoder_reply_splits_by_placeholder_ranges() {
    let params = json!({
        "a": {"item_indices": [0]},
        "b": {"item_indices": [1]},
    });
    let grid = Some(b"grid".to_vec());
    // Out-of-order ranges are sorted. "c" has no kwargs, so it cannot skip
    // preprocessing.
    let response = reply(
        vec![1, 1, 1, 1, 1, 1, 1],
        &[
            ("b", 2, 3, grid.clone()),
            ("a", 0, 2, grid.clone()),
            ("c", 5, 2, None),
        ],
        params,
    );
    let split = split_reply(&response, 3).unwrap();
    assert_eq!(
        split.items[0],
        published("a", Some(vec![1, 1]), Some(b"grid"))
    );
    assert_eq!(
        split.items[1],
        published("b", Some(vec![1, 1, 1]), Some(b"grid"))
    );
    assert_eq!(split.items[2], published("c", Some(vec![1, 1]), None));
    assert_eq!(split.ec_transfer_params.len(), 2);

    // Text around the features is the vision budget; each range still expands.
    let with_text = reply(
        vec![50, 1, 1, 1, 51],
        &[("a", 1, 3, grid.clone())],
        json!({"a": {}}),
    );
    let split = split_reply(&with_text, 1).unwrap();
    assert_eq!(
        split.items[0],
        published("a", Some(vec![1, 1, 1]), Some(b"grid"))
    );

    let gap = reply(
        vec![1, 1, 9, 1],
        &[("a", 0, 2, grid.clone()), ("b", 3, 1, grid)],
        json!({"a": {}, "b": {}}),
    );
    let split = split_reply(&gap, 2).unwrap();
    assert_eq!(
        split.items[0].as_ref().unwrap().tokens.as_deref(),
        Some(&[1, 1][..])
    );
    assert_eq!(
        split.items[1].as_ref().unwrap().tokens.as_deref(),
        Some(&[1][..])
    );

    let short = reply(vec![1], &[("a", 0, 1, Some(b"grid".to_vec()))], json!({}));
    assert!(split_reply(&short, 2)
        .unwrap_err()
        .contains("1 media features for 2"));

    let mut aborted = reply(vec![1], &[("a", 0, 1, Some(b"grid".to_vec()))], json!({}));
    aborted
        .outputs
        .as_mut()
        .unwrap()
        .finish_info
        .as_mut()
        .unwrap()
        .finish_reason = pb::finish_info::FinishReason::Aborted as i32;
    assert!(split_reply(&aborted, 1).unwrap_err().contains("aborted"));
}
