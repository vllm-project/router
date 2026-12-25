use super::*;

#[path = "../common/grpc_kv_fixture.rs"]
mod kv_fixture;
use kv_fixture::{KvPublisher, TOPIC};

fn history_reason_count(
    handle: &metrics_exporter_prometheus::PrometheusHandle,
    reasons: &[&str],
) -> u64 {
    handle
        .render()
        .lines()
        .filter(|line| {
            line.starts_with("vllm_router_history_decisions_total{")
                && reasons
                    .iter()
                    .any(|reason| line.contains(&format!("reason=\"{reason}\"")))
        })
        .map(|line| {
            line.split_whitespace()
                .last()
                .unwrap()
                .parse::<u64>()
                .unwrap()
        })
        .sum()
}

/// A failed completion leaves the next pick cold. A successful stream
/// then makes its worker eligible for the same prompt on the routing probe.
#[tokio::test]
async fn grpc_history_observes_valid_output_for_completion() {
    check_completion_history(1).await;
}

#[tokio::test]
async fn grpc_history_rejects_a_second_rank_without_a_zmq_endpoint() {
    check_completion_history(2).await;
}

async fn check_completion_history(rank_count: u32) {
    use std::sync::atomic::AtomicUsize;
    use vllm_router_rs::backend::control::KvEventSourcesResponse;
    use vllm_router_rs::backend::pb::{KvEventSource, ParallelismInfo};
    use vllm_router_rs::kv_index::RoutableTarget;
    use vllm_router_rs::policies::KvAwarePolicy;

    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _metrics = metrics::set_default_local_recorder(&recorder);
    let hits = || history_reason_count(&handle, &["eligible_ordinary", "override"]);

    // Share the single abort across workers, regardless of the initial tie.
    let mut state = MockVllmRs {
        aborted_finishes_remaining: Arc::new(AtomicUsize::new(1)),
        ..Default::default()
    };
    let mut workers = Vec::new();
    let mut publishers = Vec::new();
    let mut sources = serde_json::Map::new();
    state.server_info.kv_block_size = 16;
    state.server_info.parallelism = Some(ParallelismInfo {
        data_parallel_size: rank_count,
        ..Default::default()
    });
    for _ in 0..2 {
        let publisher = KvPublisher::bind();
        // Only rank 0 has a replayable publisher. Every rank also reports
        // a live-only stream, including rank 0 itself.
        let mut reported = vec![KvEventSource {
            transport: "zmq".into(),
            endpoint: publisher.endpoint.clone(),
            replay_endpoint: publisher.replay_endpoint.clone(),
            topic: TOPIC.into(),
            data_parallel_rank: Some(0),
            encoding: "msgpack".into(),
            schema_version: 1,
            ..Default::default()
        }];
        reported.extend((0..rank_count).map(|rank| KvEventSource {
            transport: "grpc".into(),
            data_parallel_rank: Some(rank),
            ..Default::default()
        }));
        let worker = MockVllmRsServer::spawn_with_control(
            MockVllmRs {
                captured: Default::default(),
                ..state.clone()
            },
            Some(KvEventSourcesResponse {
                sources: reported,
                kv_routing_capabilities: None,
            }),
        )
        .await;
        sources.insert(
            worker.grpc_url.clone(),
            json!({
                "endpoints": [publisher.endpoint],
                "replay_endpoints": [publisher.replay_endpoint],
                "topic": TOPIC,
                "block_size": 16, "model": "test-model",
                "hybrid": publisher.layout("test-model", 16)
            }),
        );
        workers.push(worker);
        publishers.push(publisher);
    }
    let urls: Vec<_> = workers
        .iter()
        .map(|worker| worker.grpc_url.clone())
        .collect();
    let mut config = test_config(urls.clone());
    config.kv_aware_completion_history = true;
    config.policy = serde_json::from_value(json!({
        "type": "kv_aware", "router_temperature": 0.0,
        "static_kv_event_sources": sources
    }))
    .unwrap();
    let ctx = create_test_context(config.clone());
    let router = Router::new(urls, &ctx).await.unwrap();
    for publisher in &publishers {
        // Prove the source contract without warming the request used below.
        publisher.restore(&[7; 16], 16).await;
    }
    router.pin_test_token_ids(vec![42; 33]);
    let app = create_test_app(Arc::new(router), reqwest::Client::new(), &config);

    let mut request = completion_body();
    request["prompt"] = json!(vec![42; 33]);
    let aborted = body_json(post_completion(app.clone(), request.clone()).await).await;
    assert_eq!(aborted["choices"][0]["finish_reason"], "abort");
    let cold = history_reason_count(&handle, &["no_overlap"]);
    let before: Vec<_> = workers.iter().map(|w| w.captured().len()).collect();

    request["stream"] = true.into();
    let stream = post_completion(app.clone(), request.clone()).await;
    assert!(stream.status().is_success());
    assert!(body_text(stream).await.contains("data: [DONE]"));
    if rank_count == 1 {
        assert_eq!(history_reason_count(&handle, &["no_overlap"]), cold + 1);
    }
    assert_eq!(hits(), 0);
    let selected = workers
        .iter()
        .zip(&before)
        .position(|(worker, &count)| worker.captured().len() > count)
        .expect("stream must reach a worker");

    request["stream"] = false.into();
    let probe = body_json(post_completion(app, request).await).await;
    assert_eq!(probe["choices"][0]["finish_reason"], "stop");
    if rank_count == 1 {
        assert_eq!(hits(), 1);
        assert_eq!(workers[selected].captured().len(), before[selected] + 2);
    } else {
        assert_eq!(hits(), 0);
    }

    let policy = ctx.policy_registry.get_default_policy();
    let slots = policy
        .as_any()
        .downcast_ref::<KvAwarePolicy>()
        .unwrap()
        .slot_manager()
        .unwrap();
    for worker in &workers {
        let target = RoutableTarget {
            instance_id: worker.grpc_url.clone().into(),
            dp_rank: 0,
        };
        assert_eq!(slots.sample(&target), Default::default());
        let registered = ctx.worker_registry.get_by_url(&worker.grpc_url).unwrap();
        assert_eq!(registered.load(), 0);
    }
}
