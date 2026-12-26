//! Per-subscription liveness and recovery metrics. Both use the same bounded source slot.
//! `recv` records `vllm_router_kv_batch_rejections_total{reason="invalid_envelope"}`
//! once on receipt, before replay can recheck a buffered frame.
use super::event_stream::{EventStream, StreamLease};
use super::transport::live_sequence;
use crate::metrics::RouterMetrics;
use metrics::Gauge;
use parking_lot::Mutex;
use std::sync::Arc;
use std::time::Duration;
use tokio::time::Instant;

// Reuse labels across worker churn. The high-water mark is the peak number
// of simultaneous subscriptions rather than the number of worker URLs seen.
static SOURCE_SLOTS: Mutex<Vec<bool>> = Mutex::new(Vec::new());

struct StateGauges([(&'static str, Gauge); 4]);

impl StateGauges {
    fn new(slot: usize) -> Self {
        Self(["cold", "exact", "degraded", "fallback"].map(|state| {
            (state, metrics::gauge!("vllm_router_kv_source_state", "source" => slot.to_string(), "state" => state))
        }))
    }

    fn set(&self, current: Option<&str>) {
        for (state, gauge) in &self.0 {
            gauge.set(if Some(*state) == current { 1.0 } else { 0.0 });
        }
    }
}

impl Drop for StateGauges {
    fn drop(&mut self) {
        self.set(None);
    }
}

pub(super) struct SourceAge {
    slot: usize,
    last_seen: Mutex<Instant>,
    gauge: Gauge,
}

impl SourceAge {
    pub(super) fn new(source: &str, rank: u32, pub_endpoint: &str) -> Self {
        let mut slots = SOURCE_SLOTS.lock();
        let slot = slots.iter().position(|used| !*used).unwrap_or(slots.len());
        if slot == slots.len() {
            slots.push(true);
        } else {
            slots[slot] = true;
        }
        drop(slots);
        tracing::info!(
            source,
            rank,
            pub_endpoint,
            metric_slot = slot,
            "assigned KV source age metric"
        );
        let gauge = metrics::gauge!("vllm_router_kv_source_last_event_age_seconds", "source" => slot.to_string());
        gauge.set(0.0);
        Self {
            slot,
            gauge,
            last_seen: Mutex::new(Instant::now()),
        }
    }

    pub(super) fn recv(&self, socket: &zmq::Socket, topic: &[u8]) -> zmq::Result<Vec<Vec<u8>>> {
        let frames = socket.recv_multipart(zmq::DONTWAIT)?;
        match live_sequence(&frames, topic) {
            Ok(None) => return Ok(frames),
            Ok(Some(_)) => {}
            Err(()) => RouterMetrics::record_kv_batch_rejection("invalid_envelope"),
        }
        *self.last_seen.lock() = Instant::now();
        Ok(frames)
    }

    pub(super) async fn report(&self, binding: Option<(Arc<EventStream>, StreamLease)>) {
        // Signal-only observers have no placement state. Drop the gauges before
        // the borrowed age handle can return its slot to another subscription.
        let recovery = binding.map(|(stream, lease)| (StateGauges::new(self.slot), stream, lease));
        let mut timer = tokio::time::interval(Duration::from_secs(1));
        timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            timer.tick().await;
            self.update_gauge();
            if let Some((gauges, stream, lease)) = &recovery {
                gauges.set(stream.metric_state(*lease));
            }
        }
    }

    fn update_gauge(&self) {
        self.gauge
            .set(self.last_seen.lock().elapsed().as_secs_f64());
    }
}

impl Drop for SourceAge {
    fn drop(&mut self) {
        self.gauge.set(f64::NAN);
        SOURCE_SLOTS.lock()[self.slot] = false;
    }
}

#[cfg_attr(coverage_nightly, coverage(off))]
#[cfg(all(test, feature = "cpu", feature = "ready"))]
mod tests {
    use super::*;
    use crate::kv_index::source::test_support::{
        event_batch, full_binding_with_adapter, full_store, gpu_remove,
    };
    use crate::kv_index::{KVEvent, RoutableTarget};
    use metrics_exporter_prometheus::PrometheusBuilder;
    use std::collections::BTreeSet;

    fn ingestion_series(scrape: &str) -> BTreeSet<String> {
        scrape
            .lines()
            .filter_map(|line| line.rsplit_once(' '))
            .filter_map(|(key, _)| {
                let (name, _) = key.split_once('{').unwrap_or((key, ""));
                matches!(
                    name,
                    "vllm_router_kv_events_total"
                        | "vllm_router_kv_index_errors_total"
                        | "vllm_router_kv_batch_rejections_total"
                        | "vllm_router_kv_event_warnings_total"
                        | "vllm_router_kv_source_last_event_age_seconds"
                        | "vllm_router_kv_source_state"
                )
                .then(|| key.to_owned())
            })
            .collect()
    }

    #[test]
    fn ingestion_cardinality_stays_bounded_across_workers_and_adapters() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let handle = recorder.handle();
        let mut subscriptions = Vec::new();
        let mut expected: BTreeSet<String> = [
            r#"vllm_router_kv_index_errors_total{kind="hash_contract"}"#,
            r#"vllm_router_kv_events_total{event_type="stored",status="invalid_block"}"#,
            "vllm_router_kv_events_total{event_type=\"stored\",status=\"ok\"}",
            "vllm_router_kv_events_total{event_type=\"removed\",status=\"ok\"}",
            "vllm_router_kv_event_warnings_total{kind=\"unknown_remove\"}",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        for i in 0..500 {
            let worker = format!("http://worker-{i}:8000");
            let adapter = format!("adapter-{}", i % 100);
            let source = SourceAge::new(&worker, 0, "inproc://publisher");
            expected.insert(format!(
                "vllm_router_kv_source_last_event_age_seconds{{source=\"{}\"}}",
                source.slot
            ));
            let states = StateGauges::new(source.slot);
            states.set(Some("cold"));
            for state in ["cold", "exact", "degraded", "fallback"] {
                expected.insert(format!(
                    "vllm_router_kv_source_state{{source=\"{}\",state=\"{state}\"}}",
                    source.slot
                ));
            }
            subscriptions.push((states, source));

            let index = full_binding_with_adapter(
                RoutableTarget {
                    instance_id: worker.into(),
                    dp_rank: 0,
                },
                4,
                &adapter,
                &adapter,
            );
            index.begin_empty(0);
            let store = full_store(&[1, 2, 3, 4], 4, Some((&adapter, &adapter)));
            let mut bad = store.clone();
            bad.block_hashes[0] = crate::kv_index::wire::ExternalBlockHash::Int(i);
            assert_eq!(
                index.apply_batch(0, &event_batch(vec![KVEvent::BlockStored(bad)])),
                Err(crate::kv_index::SourceError::IntBlockHashes)
            );
            index.begin_empty(0);
            let remove = gpu_remove(Some(0), store.block_hashes.clone());
            index
                .apply_batch(0, &event_batch(vec![remove, KVEvent::BlockStored(store)]))
                .unwrap();
        }
        assert_eq!(expected.len(), 2505);
        assert_eq!(ingestion_series(&handle.render()), expected);
    }

    #[tokio::test(start_paused = true)]
    async fn signal_only_observer_reports_age_without_state() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let age = SourceAge::new("worker", 0, "inproc://observer");
        let _ = tokio::time::timeout(Duration::from_millis(50), age.report(None)).await;
        let scrape = recorder.handle().render();
        assert!(scrape.contains("vllm_router_kv_source_last_event_age_seconds{"));
        assert!(!scrape.contains("vllm_router_kv_source_state{"));
    }

    #[tokio::test(start_paused = true)]
    async fn source_age_refreshes_only_on_matching_live_frames() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let handle = recorder.handle();
        let source = SourceAge::new("worker", 0, "inproc://source-age-test");
        let prefix = format!(
            "vllm_router_kv_source_last_event_age_seconds{{source=\"{}\"}} ",
            source.slot
        );
        let age = || {
            handle
                .render()
                .lines()
                .find_map(|line| line.strip_prefix(&prefix))
                .unwrap()
                .parse::<f64>()
                .unwrap()
        };
        let ctx = zmq::Context::new();
        let sender = ctx.socket(zmq::PAIR).unwrap();
        let receiver = ctx.socket(zmq::PAIR).unwrap();
        sender.bind("inproc://source-age-test").unwrap();
        receiver.connect("inproc://source-age-test").unwrap();
        assert_eq!(age(), 0.0);

        tokio::time::advance(Duration::from_secs(5)).await;
        sender.send(&b"wrong-topic"[..], 0).unwrap();
        source.recv(&receiver, b"epoch").unwrap();
        source.update_gauge();
        assert_eq!(age(), 5.0);
        assert!(!handle.render().contains("invalid_envelope"));

        // A missing payload still marks activity on the matching topic.
        let seq = 1_i64.to_be_bytes();
        sender
            .send_multipart([b"epoch".as_slice(), &seq], 0)
            .unwrap();
        source.recv(&receiver, b"epoch").unwrap();
        source.update_gauge();
        assert_eq!(age(), 0.0);
        let assert_rejections = |count| {
            let expected = format!(
                r#"vllm_router_kv_batch_rejections_total{{reason="invalid_envelope"}} {count}"#
            );
            assert!(handle.render().lines().any(|line| line == expected));
        };
        assert_rejections(1);

        // A short sequence is a second bad envelope. Invalid MessagePack
        // behind a valid envelope is counted separately by the decoder.
        for sequence in [&seq[..7], &seq[..]] {
            sender
                .send_multipart([b"epoch".as_slice(), sequence, &[0xc1]], 0)
                .unwrap();
            source.recv(&receiver, b"epoch").unwrap();
            assert_rejections(2);
        }
        drop(source);
        assert!(age().is_nan());
    }
}
