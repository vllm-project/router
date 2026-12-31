#![cfg(all(test, feature = "cpu", feature = "ready"))]

//! Strict replay recovery through the HTTP consumer's actual in-flight reservations.

use super::*;
use crate::kv_index::source::test_support::{event_payload, full_store};
use crate::kv_index::{IngestionSignal, KVEvent, KvIndexSupervisor, StorageTier, TierMatch};
use axum::routing::{get, post};
use serde_json::json;
use tokio::sync::{mpsc, oneshot};
use tokio::time::timeout;

const TOPIC: &str = "kv/completion-recovery";
const SOURCES: [&str; 2] = ["source-a", "source-b"];
const WAIT: Duration = Duration::from_secs(5);

fn store(first: u32) -> Vec<u8> {
    let ids: Vec<_> = (first..first + 32).collect();
    event_payload(
        1.0,
        &[KVEvent::BlockStored(full_store(&ids, 16, None))],
        Some(0),
    )
}

fn reply_suffix(publisher: &NativePublisher, request: &[Vec<u8>]) {
    publisher.reply(
        request,
        TOPIC,
        &[(3, &event_payload(1.0, &[], Some(0))), (4, &store(300))],
    );
}

// An idle replay asks for the next sequence even on the unaffected worker.
async fn serve_idle(
    publisher: &NativePublisher,
    cursors: &[u64],
    scenario: impl std::future::Future<Output = ()>,
) {
    tokio::pin!(scenario);
    loop {
        tokio::select! {
            () = &mut scenario => return,
            (cursor, request) = publisher.recv_replay_request() => {
                assert!(cursors.contains(&cursor), "unexpected replay cursor {cursor}");
                publisher.reply(&request, TOPIC, &[]);
            }
        }
    }
}

struct Recovery {
    router: Router,
    workers: Vec<Arc<dyn Worker>>,
    servers: Vec<tokio::task::JoinHandle<()>>,
    signals: mpsc::Receiver<IngestionSignal>,
    requests: mpsc::UnboundedReceiver<(usize, bytes::Bytes, oneshot::Sender<()>)>,
}

impl Drop for Recovery {
    fn drop(&mut self) {
        self.router.kv_index_supervisor.as_ref().unwrap().shutdown();
        for server in &self.servers {
            server.abort();
        }
    }
}

impl Recovery {
    async fn new(a: &NativePublisher, b: &NativePublisher) -> Self {
        // Observe A's replacement SUB even if the old pipe is still closing.
        a.live.set_xpub_verbose(true).unwrap();
        let mut router = create_test_kv_router();
        router.retry_config.max_retries = 0;
        let (mut supervisor, signals) = KvIndexSupervisor::new_http_full_attention(Client::new());
        supervisor.set_strict_recovery(true);
        let supervisor = Arc::new(supervisor);
        router.kv_index_supervisor = Some(supervisor.clone());
        let (captured, requests) = mpsc::unbounded_channel();
        let mut fixture = Self {
            router,
            workers: vec![],
            servers: vec![],
            signals,
            requests,
        };
        let policy = fixture.router.policy_registry.get_default_policy();
        for (index, publisher) in [a, b].into_iter().enumerate() {
            let sources = publisher.sources(0, TOPIC);
            let captured = captured.clone();
            let info = json!({
                "model_id": "qwen3", "instance_id": SOURCES[index], "kv_block_size": 16
            });
            let layout = plain_native_layout("qwen3", 0, 16, TOPIC);
            let app = axum::Router::new()
                .route("/get_server_info", get(move || async move { Json(info) }))
                .route(
                    "/kv_event_sources",
                    get(move || async move { Json(sources) }),
                )
                .route(
                    "/kv_routing_capabilities",
                    get(move || async move { Json(layout) }),
                )
                .route(
                    "/v1/completions",
                    post(move |body: bytes::Bytes| {
                        let (release, held) = oneshot::channel();
                        captured.send((index, body, release)).unwrap();
                        async move {
                            held.await.unwrap();
                            Json(json!({"choices":[{"text":"ok","finish_reason":"stop"}]}))
                        }
                    }),
                );
            let (url, server) = spawn_mock_http_worker(app).await;
            fixture.servers.push(server);
            let worker: Arc<dyn Worker> = Arc::new(BasicWorker::new(url, WorkerType::Regular));
            fixture.router.worker_registry.register(worker.clone());
            let info = supervisor.on_worker_added(worker.url()).await.unwrap();
            kv_aware_ops(policy.as_ref()).unwrap().register_worker(
                worker.as_ref(),
                Some(&info),
                supervisor.match_provider_for_worker(worker.url()),
            );
            fixture.workers.push(worker);
        }
        // Only A will be gapped. B is an independently seeded control.
        for (index, publisher, first) in [(0, a, 100), (1, b, 500)] {
            publisher.subscribed(TOPIC).await;
            let request = publisher.replay_request(0).await;
            publisher.reply(&request, TOPIC, &[(0, &store(first))]);
            fixture.wait_for_prefix(index, first).await;
        }
        fixture
    }

    fn matches(&self, index: usize, first: u32) -> Vec<TierMatch> {
        let worker = &self.workers[index];
        let mut hits = self
            .router
            .kv_index_supervisor
            .as_ref()
            .unwrap()
            .match_provider_for_worker(worker.url())
            .unwrap()
            .matches(&(first..first + 33).collect::<Vec<_>>(), 16, None, 0);
        // The index uses publisher identity. HTTP load accounting uses the URL.
        hits.retain(|hit| hit.target.instance_id.as_ref() == SOURCES[index]);
        hits
    }

    async fn wait_for_prefix(&self, index: usize, first: u32) {
        wait_for_kv(|| !self.matches(index, first).is_empty()).await;
        self.assert_hit(index, first);
    }

    fn assert_hit(&self, index: usize, first: u32) {
        let hits = self.matches(index, first);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].tier, StorageTier::Device);
        assert_eq!(hits[0].target.dp_rank, 0);
        assert_eq!(hits[0].segments, vec![(0, 2)]);
    }

    async fn request_a(&mut self, first: u32, expected_tokens: u64) {
        let policy = self.router.policy_registry.get_default_policy();
        let kv = kv_aware_policy(policy.as_ref()).unwrap();
        let manager = kv.slot_manager().unwrap();
        let a = kv.target_for_worker(self.workers[0].as_ref());
        let b = kv.target_for_worker(self.workers[1].as_ref());
        // Keep the healthy peer eligible but busier than a full-cost request on A.
        let background = LoadSample {
            active_prefill_tokens: 100,
            active_requests: 1,
        };
        manager.begin_prefill(&b, 100);
        self.workers[1].increment_load();
        let held = RequestLoadGuard::new(
            Some(self.workers[1].clone()),
            Some(KvRequestSlot::new(manager.clone(), b.clone(), 100, None)),
        );
        let ids = serde_json::to_string(&(first..first + 33).collect::<Vec<_>>()).unwrap();
        let raw = bytes::Bytes::from(format!(r#" {{ "model":"qwen3", "prompt":{ids} }} "#));
        let request = Arc::new(serde_json::from_slice(&raw).unwrap());
        let route = self
            .router
            .route_completion_raw(None, request, raw.clone(), None);
        let inspect = async {
            let (index, body, release) = self.requests.recv().await.unwrap();
            assert_eq!(index, 0, "A remains a legal candidate");
            assert_eq!(body, raw);
            assert_eq!((self.workers[0].load(), self.workers[1].load()), (1, 1));
            assert_eq!(
                manager.sample(&a),
                LoadSample {
                    active_prefill_tokens: expected_tokens,
                    active_requests: 1
                }
            );
            assert_eq!(manager.sample(&b), background);
            release.send(()).unwrap();
        };
        let (response, ()) = timeout(WAIT, async { tokio::join!(route, inspect) })
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(manager.sample(&a), LoadSample::default());
        assert_eq!(manager.sample(&b), background);
        drop(held);
        assert_history_idle(kv, &self.workers);
    }

    async fn fail_replay(&mut self, a: &NativePublisher) -> Vec<Vec<u8>> {
        serve_idle(a, &[1], self.request_a(100, 1)).await;
        let seq2 = store(200);
        a.send(TOPIC, 2, &seq2);
        let gap = timeout(WAIT, async {
            loop {
                let request = a.replay_request(1).await;
                // Idle reconcile uses the same cursor. Wait for the gap signal.
                if std::iter::from_fn(|| self.signals.try_recv().ok()).any(|signal| {
                    matches!(signal, IngestionSignal::Gap { source, from_seq: 1, to_seq: 1 }
                        if source.as_ref() == SOURCES[0])
                }) {
                    break request;
                }
                a.reply(&request, TOPIC, &[]);
            }
        })
        .await
        .expect("A did not request replay for the gap");
        // Both retries must arrive before the 5s replay inactivity timeout could
        // produce the same cursor without consuming our truncated replies.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(4);
        let retry = tokio::time::timeout_at(deadline, async {
            a.reply(&gap, TOPIC, &[(2, &seq2)]);
            let retry = a.replay_request(0).await;
            assert!(self.matches(0, 100).is_empty());
            assert!(self.matches(0, 200).is_empty());
            self.request_a(200, 33).await;
            self.assert_hit(1, 500);
            reply_suffix(a, &retry);
            a.replay_request(0).await
        })
        .await
        .expect("A did not reject both replies before inactivity could explain a retry");
        assert!(
            tokio::time::Instant::now() < deadline,
            "late replay barrier"
        );
        retry
    }
}

#[tokio::test]
async fn completion_failed_replay_then_suffix_replay_keeps_full_cost() {
    let (a, b) = (NativePublisher::new(), NativePublisher::new());
    let mut f = Recovery::new(&a, &b).await;
    serve_idle(&b, &[1], async {
        f.fail_replay(&a).await;
        f.request_a(300, 33).await;
        assert!(f.matches(0, 300).is_empty());
        f.assert_hit(1, 500);
    })
    .await;
}

#[tokio::test]
async fn completion_validated_clear_restores_only_new_prefix_credit() {
    let (a, b) = (NativePublisher::new(), NativePublisher::new());
    let mut f = Recovery::new(&a, &b).await;
    serve_idle(&b, &[1], async {
        let retry = f.fail_replay(&a).await;
        reply_suffix(&a, &retry);
        // Strict recovery only accepts a fresh live Clear on the new SUB.
        a.subscribed(TOPIC).await;
        let clear = KVEvent::AllBlocksCleared(Default::default());
        a.send(TOPIC, 5, &event_payload(1.0, &[clear], Some(0)));
        timeout(WAIT, async {
            while let Some(signal) = f.signals.recv().await {
                if matches!(signal, IngestionSignal::Invalidated {
                    source, dp_rank: 0, reason: "engine cleared KV cache"
                } if source.as_ref() == SOURCES[0])
                {
                    return;
                }
            }
            panic!("ingestion signal channel closed");
        })
        .await
        .expect("A did not apply the live Clear");
        for old in [100, 200, 300] {
            assert!(f.matches(0, old).is_empty());
        }
        serve_idle(&a, &[6, 7], async {
            f.request_a(200, 33).await;
            a.send(TOPIC, 6, &store(300));
            f.wait_for_prefix(0, 300).await;
            f.request_a(300, 1).await;
        })
        .await;
        assert!(f.matches(0, 100).is_empty());
        assert!(f.matches(0, 200).is_empty());
        f.assert_hit(1, 500);
    })
    .await;
}
