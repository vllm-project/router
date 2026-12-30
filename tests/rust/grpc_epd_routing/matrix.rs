//! CPU-only requests through the chat routers. Worker replies depend on the
//! received source so a swapped, missing or duplicated item changes the result.
use super::*;
use common::mock_vllm_rs::CapturedGrpcGenerate;
use pb::kv_cache_parameters::EcTransferParamsEncoding::EcTransferParamsJson;
use pb::Modality;
use tonic::Code;
use Modality::{Audio, Image, Video};

#[derive(Clone, Copy, PartialEq)]
enum Pool {
    Combined,
    Split,
}
use Pool::*;

fn url(kind: Modality, id: usize) -> String {
    format!("http://media.test/{kind:?}/{id}")
}

fn part(kind: Modality, id: usize) -> Value {
    let key = match kind {
        Image => "image_url",
        Video => "video_url",
        Audio => "audio_url",
        _ => unreachable!(),
    };
    json!({"type": key, (key): {"url": url(kind, id)}})
}

fn marker(kind: Modality) -> u32 {
    match kind {
        Image => 1,
        Video => 2,
        Audio => 3,
        _ => unreachable!(),
    }
}

fn chat(messages: Value, stream: bool) -> ChatCompletionRequest {
    serde_json::from_value(json!({
        "model": "test-model", "messages": messages, "max_tokens": 8, "stream": stream,
    }))
    .unwrap()
}

fn user(content: Value, stream: bool) -> ChatCompletionRequest {
    chat(json!([{"role": "user", "content": content}]), stream)
}

fn finished() -> pb::GenerateResponse {
    pb::GenerateResponse {
        outputs: Some(pb::SequenceOutput {
            text: "ok".into(),
            num_tokens: 1,
            token_ids: vec![7],
            finish_info: Some(pb::FinishInfo {
                num_output_tokens: 1,
                finish_reason: FinishReason::Length as i32,
                ..Default::default()
            }),
            ..Default::default()
        }),
        ..Default::default()
    }
}

// Each URL ends in an item number. Return two distinct pads per item and
// offsets local to the encoder batch, not the final consumer prompt.
fn encode(request: &pb::GenerateRequest) -> Result<pb::GenerateResponse, Code> {
    let mut info = pb::PromptInfo::default();
    let mut handles = serde_json::Map::new();
    for (i, item) in request.media.iter().enumerate() {
        let Some(Source::Url(source)) = &item.source else {
            return Err(Code::InvalidArgument);
        };
        let id: u32 = source
            .rsplit('/')
            .next()
            .unwrap()
            .parse()
            .map_err(|_| Code::InvalidArgument)?;
        let name = format!("feature-{id}");
        handles.insert(name.clone(), json!({"metadata": {}, "item_indices": [i]}));
        info.media.push(pb::MediaItem {
            modality: item.modality,
            source: Some(Source::Features(pb::PreprocessedMediaFeatures {
                identifier: name,
                mm_hash: Some(format!("hash-{id}")),
                offset: info.token_ids.len() as u64,
                length: 2,
                is_embed: vec![true; 2],
                kwargs: Some(b"grid".to_vec()),
            })),
            ..Default::default()
        });
        info.token_ids.extend([100 + id, 200 + id]);
    }
    info.num_prompt_tokens = info.token_ids.len() as u32;
    let mut reply = finished();
    reply.prompt_info = Some(info);
    reply
        .outputs
        .as_mut()
        .unwrap()
        .finish_info
        .as_mut()
        .unwrap()
        .ec_transfer_params = Some(json_to_proto_struct(&Value::Object(handles)).unwrap());
    Ok(reply)
}

fn kv(engine: &str) -> Value {
    json!({"do_remote_prefill": true, "do_remote_decode": false, "remote_engine_id": engine,
        "remote_block_ids": [[7, 8]], "remote_host": "prefill", "remote_port": 5600, "tp_size": 1})
}

fn prefill(request: &pb::GenerateRequest) -> Result<pb::GenerateResponse, Code> {
    let mut reply = finished();
    let engine = match request.media.first().and_then(|item| item.source.as_ref()) {
        Some(Source::Features(feature)) => &feature.identifier,
        _ => "text",
    };
    reply
        .outputs
        .as_mut()
        .unwrap()
        .finish_info
        .as_mut()
        .unwrap()
        .kv_transfer_params = Some(json_to_proto_struct(&kv(engine)).unwrap());
    Ok(reply)
}

fn encoder() -> MockVllmRs {
    MockVllmRs {
        reply_for: Some(encode),
        ..mock_reporting("0.36.0")
    }
}

struct Fixture {
    router: Box<dyn RouterTrait>,
    encoders: Vec<MockVllmRsServer>,
    worker: MockVllmRsServer,
    decode: Option<MockVllmRsServer>,
    _slot: tokio::sync::SemaphorePermit<'static>,
}

impl Fixture {
    async fn new(pool: Pool, prompt: Vec<u32>, encoders: Vec<MockVllmRs>) -> Self {
        let worker = MockVllmRs {
            reply_for: if pool == Split { Some(prefill) } else { None },
            ..mock_reporting("0.36.0")
        };
        Self::start(pool, prompt, encoders, worker).await
    }

    async fn start(
        pool: Pool,
        prompt: Vec<u32>,
        states: Vec<MockVllmRs>,
        worker: MockVllmRs,
    ) -> Self {
        // On large hosts libtest can start the whole matrix at once, starving
        // the loopback health probes. Keep each case's four clients concurrent.
        static SLOTS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(4);
        let slot = SLOTS.acquire().await.unwrap();
        let mut encoders = Vec::new();
        for state in states {
            encoders.push(MockVllmRsServer::spawn_with_state(state).await);
        }
        let mut config = epd_config(&encoders[0], None);
        config.epd.as_mut().unwrap().encoder_urls =
            encoders.iter().map(|e| e.grpc_url.clone()).collect();
        let worker = MockVllmRsServer::spawn_with_state(worker).await;
        if pool == Split {
            let decode = spawn_epd().await;
            let router = split_router_with(config, &worker, &decode).await;
            router.pin_test_token_ids(prompt);
            Self {
                router: Box::new(router),
                encoders,
                worker,
                decode: Some(decode),
                _slot: slot,
            }
        } else {
            let router = Router::new(vec![worker.grpc_url.clone()], &create_test_context(config))
                .await
                .unwrap();
            router.pin_test_token_ids(prompt);
            Self {
                router: Box::new(router),
                encoders,
                worker,
                decode: None,
                _slot: slot,
            }
        }
    }

    async fn send(&self, request: &ChatCompletionRequest) -> (StatusCode, String) {
        read(self.router.route_chat(None, request, None).await).await
    }

    async fn success(&self, request: &ChatCompletionRequest) {
        let (status, body) = self.send(request).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        if request.stream {
            assert!(body.contains("hello from worker"), "{body}");
            assert!(body.trim_end().ends_with("data: [DONE]"), "{body}");
        } else {
            assert_eq!(
                serde_json::from_str::<Value>(&body).unwrap()["choices"][0]["message"]["content"],
                "hello from worker"
            );
        }
    }
}

fn check_consumer(sent: &pb::GenerateRequest, kinds: &[Modality], first: usize) {
    let mut expected = vec![50];
    assert_eq!(sent.media.len(), kinds.len());
    if kinds.is_empty() {
        assert!(!has_ec_params(sent));
    } else {
        let Some(EcTransferParamsJson(raw)) =
            &sent.kv.as_ref().unwrap().ec_transfer_params_encoding
        else {
            panic!("expected EC parameters")
        };
        let ec: Value = serde_json::from_str(raw).unwrap();
        assert_eq!(ec["ec_items"].as_array().unwrap().len(), kinds.len());
        for (i, kind) in kinds.iter().enumerate() {
            let id = first + i;
            let item = &sent.media[i];
            assert_eq!(item.modality, *kind as i32);
            let Some(Source::Features(feature)) = &item.source else {
                panic!("raw item {i}")
            };
            assert_eq!(feature.identifier, format!("feature-{id}"));
            assert_eq!(feature.mm_hash, Some(format!("hash-{id}")));
            assert_eq!((feature.offset, feature.length), (expected.len() as u64, 2));
            assert_eq!(ec["ec_items"][i]["mm_hash"], feature.identifier);
            assert!(ec[feature.identifier.as_str()].is_object());
            expected.extend([100 + id as u32, 200 + id as u32, 51 + i as u32]);
        }
    }
    assert_eq!(prompt_ids(sent), expected);
}

fn check_decode(sent: &pb::GenerateRequest, decoded: &CapturedGrpcGenerate, engine: &str) {
    assert_eq!(decoded.token_ids, prompt_ids(sent));
    assert_eq!(decoded.request.media, sent.media);
    assert!(!has_ec_params(&decoded.request));
    assert_eq!(decoded.kv_transfer_params.as_ref(), Some(&kv(engine)));
}

async fn exercise(pool: Pool, stream: bool, kinds: &[Modality], history: bool) {
    let mut content = vec![json!({"type":"text", "text":"Compare"})];
    let mut prompt = vec![50];
    for (i, &kind) in kinds.iter().enumerate() {
        content.push(part(kind, i));
        content.push(json!({"type":"text", "text":format!("item {i}")}));
        prompt.extend([marker(kind), 51 + i as u32]);
    }
    let request = if history {
        chat(
            json!([
                {"role":"user", "content":content},
                {"role":"assistant", "content":"It is a vehicle."},
                {"role":"user", "content":"Which one?"}
            ]),
            stream,
        )
    } else {
        user(Value::Array(content), stream)
    };

    // With two encoders the first and third images form a non-contiguous batch.
    let mut encoders = vec![encoder()];
    let distributed = kinds == [Image, Image, Image];
    if distributed {
        encoders.push(encoder());
    }
    let f = Fixture::new(pool, prompt, encoders).await;
    f.success(&request).await;

    let mut groups = Vec::new();
    for (worker, server) in f.encoders.iter().enumerate() {
        for call in server.captured() {
            assert!(call.request.response.unwrap().prompt_media);
            let batch: Vec<_> = call
                .request
                .media
                .iter()
                .map(|item| {
                    let Some(Source::Url(source)) = &item.source else {
                        panic!("expected URL")
                    };
                    let i = kinds
                        .iter()
                        .enumerate()
                        .position(|(i, &k)| url(k, i) == *source)
                        .unwrap();
                    assert_eq!(item.modality, kinds[i] as i32);
                    i
                })
                .collect();
            groups.push((worker, batch));
        }
    }
    // RPC arrival order is unconstrained. Order inside each batch matters.
    groups.sort();
    if distributed {
        assert_eq!(groups, [(0, vec![0, 2]), (1, vec![1])]);
    } else {
        let expected: Vec<_> = (0..kinds.len()).map(|i| (0, vec![i])).collect();
        assert_eq!(groups, expected);
    }
    assert_eq!(f.worker.captured().len(), 1);
    let sent = last_request(&f.worker);
    check_consumer(&sent, kinds, 0);
    if let Some(decode) = &f.decode {
        let calls = decode.captured();
        assert_eq!(calls.len(), 1);
        check_decode(
            &sent,
            &calls[0],
            if kinds.is_empty() {
                "text"
            } else {
                "feature-0"
            },
        );
    }
}

macro_rules! cases {
    ($($name:ident: $pool:ident, $stream:literal, [$($kind:ident),*];)*) => {
        $(
            #[tokio::test]
            async fn $name() {
                exercise($pool, $stream, &[$($kind),*], false).await;
            }
        )*
    };
}

cases! {
    text_pd: Combined, true, [];
    text_split: Split, false, [];
    image_pd: Combined, false, [Image];
    image_split: Split, true, [Image];
    three_images_pd: Combined, true, [Image, Image, Image];
    three_images_split: Split, false, [Image, Image, Image];
    video_pd_stream: Combined, true, [Video];
    video_split_buffered: Split, false, [Video];
    two_videos_pd: Combined, false, [Video, Video];
    two_videos_split: Split, true, [Video, Video];
    audio_pd: Combined, false, [Audio];
    audio_split: Split, true, [Audio];
    two_audios_pd: Combined, true, [Audio, Audio];
    two_audios_split: Split, false, [Audio, Audio];
    image_then_video: Combined, false, [Image, Video];
    video_then_image: Split, true, [Video, Image];
    audio_then_image: Combined, true, [Audio, Image];
    video_then_audio: Split, false, [Video, Audio];
    mixed_pd_stream: Combined, true, [Image, Video, Audio];
    mixed_split_buffered: Split, false, [Image, Video, Audio];
}

#[tokio::test]
async fn image_in_history_pd() {
    exercise(Combined, false, &[Image], true).await;
}

#[tokio::test]
async fn video_and_audio_in_history_split() {
    exercise(Split, true, &[Video, Audio], true).await;
}

// Hold one encoder per request. All four requests must reach the encoder
// pool before any can complete, then release them in reverse assignment order.
async fn concurrent(pool: Pool, kinds: &[Modality], stream: bool) {
    let gates: Vec<_> = (0..4).map(|_| HoldGate::hold_all()).collect();
    let mut states = Vec::new();
    for gate in &gates {
        states.push(MockVllmRs {
            hold: Some(gate.clone()),
            ..encoder()
        });
        states.extend((1..kinds.len()).map(|_| encoder()));
    }
    let mut prompt = vec![50];
    for (i, &kind) in kinds.iter().enumerate() {
        prompt.extend([marker(kind), 51 + i as u32]);
    }
    let f = Fixture::new(pool, prompt, states).await;
    let requests: Vec<_> = (0..4)
        .map(|client| {
            let mut content = vec![json!({"type":"text","text":"compare"})];
            for (i, &kind) in kinds.iter().enumerate() {
                content.push(part(kind, client * 10 + i));
                content.push(json!({"type":"text","text":"next"}));
            }
            let mut request = user(Value::Array(content), stream);
            request
                .other
                .insert("cache_salt".into(), json!(format!("client-{client}")));
            request
        })
        .collect();
    let send = futures_util::future::join_all(requests.iter().map(|req| f.success(req)));
    let last = f.decode.as_ref().unwrap_or(&f.worker);
    let release = async {
        while f.encoders.iter().any(|e| e.captured().is_empty()) {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        assert!(f.worker.captured().is_empty());
        for (i, gate) in gates.iter().rev().enumerate() {
            gate.release();
            while last.captured().len() <= i {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        }
    };
    tokio::time::timeout(Duration::from_secs(15), async {
        tokio::join!(send, release);
    })
    .await
    .expect("overlapping requests did not drain");
    let sent = f.worker.captured();
    assert_eq!(sent.len(), 4);
    assert_eq!(last.captured().len(), 4);
    let mut transfers = std::collections::HashSet::new();
    for client in 0..4 {
        let salt = format!("client-{client}");
        let call = sent.iter().find(|c| c.cache_salt == salt).unwrap();
        check_consumer(&call.request, kinds, client * 10);
        let Some(EcTransferParamsJson(raw)) = &call
            .request
            .kv
            .as_ref()
            .unwrap()
            .ec_transfer_params_encoding
        else {
            panic!("missing EC")
        };
        let ec: Value = serde_json::from_str(raw).unwrap();
        for item in ec["ec_items"].as_array().unwrap() {
            assert!(transfers.insert(item["transfer_id"].as_str().unwrap().to_owned()));
        }
        if let Some(decode) = &f.decode {
            let calls = decode.captured();
            let decoded = calls.iter().find(|c| c.cache_salt == salt).unwrap();
            check_decode(&call.request, decoded, &format!("feature-{}", client * 10));
        }
    }
}

#[tokio::test]
async fn concurrent_images_pd() {
    concurrent(Combined, &[Image], false).await;
}

#[tokio::test]
async fn concurrent_audio_split() {
    concurrent(Split, &[Audio], true).await;
}

#[tokio::test]
async fn concurrent_image_video_split() {
    concurrent(Split, &[Image, Video], false).await;
}

#[tokio::test]
async fn missing_audio_data_skips_all_stages() {
    let f = Fixture::new(Split, vec![50, 3, 51], vec![encoder()]).await;
    let request = user(
        json!([{"type":"input_audio", "input_audio":{"format":"wav"}}]),
        false,
    );
    let (status, body) = f.send(&request).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body.contains("input_audio"), "{body}");
    assert!(f.encoders[0].captured().is_empty());
    assert!(f.worker.captured().is_empty());
    assert!(f.decode.unwrap().captured().is_empty());
}

#[tokio::test]
async fn rejected_image_does_not_fall_back() {
    let f = Fixture::new(Combined, vec![50, 1, 51], vec![encoder()]).await;
    *f.encoders[0].state.next_generate.lock().unwrap() =
        Some(Err(tonic::Status::invalid_argument("bad image")));
    let (status, body) = f.send(&user(json!([part(Image, 0)]), false)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(f.encoders[0].captured().len(), 1);
    assert!(f.worker.captured().is_empty());
}

#[tokio::test]
async fn audio_deadline_sends_raw_to_pd() {
    let f = Fixture::new(Combined, vec![50, 3, 51], vec![encoder()]).await;
    *f.encoders[0].state.next_generate.lock().unwrap() =
        Some(Err(tonic::Status::deadline_exceeded("slow audio")));
    f.success(&user(json!([part(Audio, 0)]), false)).await;
    assert_eq!(f.encoders[0].captured().len(), 1);
    let sent = last_request(&f.worker);
    assert_eq!(sent.media, last_request(&f.encoders[0]).media);
    assert_eq!(prompt_ids(&sent), [50, 3, 51]);
    assert!(!has_ec_params(&sent));
}

#[tokio::test]
async fn incomplete_image_batch_discards_partial_features() {
    let f = Fixture::new(Combined, vec![50, 1, 51, 1, 52], vec![encoder()]).await;
    let one = pb::GenerateRequest {
        media: vec![pb::MediaItem {
            modality: Image as i32,
            source: Some(Source::Url(url(Image, 0))),
            ..Default::default()
        }],
        ..Default::default()
    };
    answer_next(&f.encoders[0], encode(&one).unwrap());
    f.success(&user(json!([part(Image, 0), part(Image, 1)]), false))
        .await;
    let raw = last_request(&f.encoders[0]);
    assert_eq!(raw.media.len(), 2);
    let sent = last_request(&f.worker);
    assert_eq!(sent.media, raw.media);
    assert!(!has_ec_params(&sent));
    assert_eq!(prompt_ids(&sent), [50, 1, 51, 1, 52]);
}

// The worker enforces this limit. The router must forward the expanded
// prompt and requested output budget, and propagate the worker's rejection.
async fn budget(total: usize, expected: StatusCode) {
    let worker = MockVllmRs {
        reply_for: Some(|request| {
            let output = request.stopping.as_ref().unwrap().max_new_tokens as usize;
            if prompt_ids(request).len() + output > 4096 {
                return Err(Code::InvalidArgument);
            }
            Ok(finished())
        }),
        ..mock_reporting("0.36.0")
    };
    let mut prompt = vec![50; total - 512 - 4];
    prompt.extend([1, 1]);
    let f = Fixture::start(Combined, prompt, vec![encoder()], worker).await;
    let mut request = user(
        json!([{"type":"text","text":"compare"},part(Image,0),part(Image,1)]),
        false,
    );
    request.max_tokens = Some(512);
    let (status, body) = f.send(&request).await;
    let calls = f.worker.captured();
    assert_eq!(calls.len(), 1, "{body}");
    let sent = &calls[0];
    assert_eq!(sent.token_ids.len(), total - 512);
    assert!(sent.token_ids.ends_with(&[100, 200, 101, 201]));
    assert_eq!(sent.max_new_tokens, 512);
    assert_eq!(status, expected, "{body}");
}

#[tokio::test]
async fn expanded_budget_4095() {
    budget(4095, StatusCode::OK).await;
}

#[tokio::test]
async fn expanded_budget_4096() {
    budget(4096, StatusCode::OK).await;
}

#[tokio::test]
async fn expanded_budget_4097() {
    budget(4097, StatusCode::BAD_REQUEST).await;
}
