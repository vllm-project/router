//! Observe one Mooncake Store publisher. Shared object keys alone cannot prove
//! that an engine can restore a prompt, so only aggregate metrics leave here.
//!
//! Like the engine-event subscriber, this cannot detect TCP half-open
//! connections or frames the publisher drops at its send HWM. An idle Store
//! master sends nothing, so a lost tail stays in the view until the next batch
//! shows the gap; the sequence and timestamp gauges of the last accepted batch
//! let an operator compare the view with the master's own counters.
use std::{collections::HashSet, ffi::OsString, io::Cursor, time::Duration};

use serde::Deserialize;
use tokio::sync::oneshot::{self, error::TryRecvError};
use tracing::{info, warn};

use super::source::{
    endpoints::canonical_endpoint,
    events::transport::{retry_backoff, ConnectionMonitor, ReadableSocket},
};

const ENDPOINT_VAR: &str = "VLLM_ROUTER_MOONCAKE_SHADOW_ENDPOINT";
const MAX_COPIES_VAR: &str = "VLLM_ROUTER_MOONCAKE_SHADOW_MAX_COPIES";

const MAX_FRAME_BYTES: usize = 1024 * 1024;
const DEFAULT_MAX_COPIES: usize = 16_384;
const MAX_COPIES_LIMIT: usize = 1 << 22;
const MAX_KEY_BYTES: usize = 1024;
const MAX_SCOPE_BYTES: usize = 256;
const MAX_EVENTS: usize = 64;

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Kind {
    Stored,
    Removed,
    Cleared,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Medium {
    Cpu,
    Disk,
}

#[derive(Deserialize)]
struct Event {
    event_id: u64,
    event_type: Kind,
    tenant_id: String,
    backend_id: String,
    dp_rank: u32,
    #[serde(deserialize_with = "Option::deserialize")]
    medium: Option<Medium>,
    object_key: Option<String>,
}

type Object = (String, String, String);

#[derive(Default)]
struct Shadow {
    cpu: HashSet<Object>,
    disk: HashSet<Object>,
    cursor: Option<(u64, u64)>,
}

/// Decode a batch and check everything that does not depend on the view, so
/// a malformed batch is rejected before it can touch any copy.
fn decode(data: &[u8]) -> Result<(i64, Vec<Event>), &'static str> {
    if data.len() > MAX_FRAME_BYTES {
        return Err("frame");
    }
    let mut reader = Cursor::new(data);
    let (timestamp_ms, events, rank): (i64, Vec<Event>, u32) =
        rmp_serde::from_read(&mut reader).map_err(|_| "payload")?;
    if reader.position() != data.len() as u64 || events.is_empty() || events.len() > MAX_EVENTS {
        return Err("payload");
    }
    if events
        .windows(2)
        .any(|pair| pair[1].event_id <= pair[0].event_id)
    {
        return Err("event_order");
    }
    for event in &events {
        if event.dp_rank != rank
            || event.backend_id.len() > MAX_SCOPE_BYTES
            || event.tenant_id.len() > MAX_SCOPE_BYTES
        {
            return Err("scope");
        }
        match (&event.event_type, &event.object_key) {
            (Kind::Cleared, key) => {
                if event.medium.is_some() || key.is_some() {
                    return Err("payload");
                }
            }
            (_, None) => return Err("object_key"),
            (_, Some(key)) => {
                if key.is_empty() || key.len() > MAX_KEY_BYTES {
                    return Err("object_key");
                }
                if event.medium.is_none() {
                    return Err("medium");
                }
            }
        }
    }
    Ok((timestamp_ms, events))
}

impl Shadow {
    /// Drop every observation. `reason` is counted as one invalidation.
    fn reset(&mut self, reason: Option<&'static str>) {
        *self = Self::default();
        if let Some(reason) = reason {
            metrics::counter!("vllm_router_mooncake_shadow_invalidations_total", "reason" => reason)
                .increment(1);
        }
        self.publish_counts();
        metrics::gauge!("vllm_router_mooncake_shadow_state").set(2.0);
    }

    fn publish_counts(&self) {
        metrics::gauge!("vllm_router_mooncake_shadow_copies", "medium" => "cpu")
            .set(self.cpu.len() as f64);
        metrics::gauge!("vllm_router_mooncake_shadow_copies", "medium" => "disk")
            .set(self.disk.len() as f64);
    }

    fn observe(&mut self, seq: u64, data: &[u8], capacity: usize) -> Result<(), &'static str> {
        let (timestamp_ms, events) = decode(data)?;
        let first = events[0].event_id;
        let last = events.last().unwrap().event_id;
        if let Some((previous_seq, previous_event)) = self.cursor {
            if previous_seq.checked_add(1) != Some(seq) || first <= previous_event {
                // A missed event might be a removal in any tenant on this stream.
                self.reset(Some("sequence"));
            }
        }
        let event_count = events.len() as u64;
        for event in events {
            let Some(key) = event.object_key else {
                let keep = |key: &Object| key.0 != event.backend_id || key.1 != event.tenant_id;
                self.cpu.retain(keep);
                self.disk.retain(keep);
                continue;
            };
            let at_capacity = self.cpu.len() + self.disk.len() >= capacity;
            // decode() already rejects both shapes below; keep them errors so a
            // future gap there cannot panic the observer.
            let copies = match event.medium {
                Some(Medium::Cpu) => &mut self.cpu,
                Some(Medium::Disk) => &mut self.disk,
                None => return Err("medium"),
            };
            let object = (event.backend_id, event.tenant_id, key);
            match event.event_type {
                Kind::Stored => {
                    if at_capacity && !copies.contains(&object) {
                        return Err("capacity");
                    }
                    copies.insert(object);
                }
                Kind::Removed => {
                    copies.remove(&object);
                }
                Kind::Cleared => return Err("payload"),
            }
        }
        self.cursor = Some((seq, last));
        metrics::gauge!("vllm_router_mooncake_shadow_state").set(1.0);
        metrics::gauge!("vllm_router_mooncake_shadow_sequence").set(seq as f64);
        metrics::gauge!("vllm_router_mooncake_shadow_last_batch_timestamp_seconds")
            .set(timestamp_ms as f64 / 1000.0);
        self.publish_counts();
        metrics::counter!("vllm_router_mooncake_shadow_events_total").increment(event_count);
        Ok(())
    }

    fn apply(&mut self, seq: u64, data: &[u8], capacity: usize) {
        let had_view = self.cursor.is_some();
        if let Err(reason) = self.observe(seq, data, capacity) {
            // Counts are published only after a complete batch or after this
            // reset. A gap in this batch already counted its invalidation.
            let reset_by_gap = had_view && self.cursor.is_none();
            self.reset((!reset_by_gap).then_some(reason));
        }
    }
}

fn receive(frames: Vec<Vec<u8>>, state: &mut Shadow, capacity: usize) {
    let message = <[Vec<u8>; 3]>::try_from(frames)
        .ok()
        .filter(|[topic, _, _]| topic.is_empty())
        .and_then(|[_, seq, payload]| {
            let seq = u64::from_be_bytes(<[u8; 8]>::try_from(&seq[..]).ok()?);
            Some((seq, payload))
        });
    match message {
        Some((seq, payload)) => state.apply(seq, &payload, capacity),
        None => state.reset(Some("frame")),
    }
}

/// Opt-in settings read from the environment.
pub(crate) struct Config {
    endpoint: String,
    max_copies: usize,
}

impl Config {
    /// `None` when the endpoint variable is unset or empty.
    pub(crate) fn from_env() -> anyhow::Result<Option<Self>> {
        Self::parse(
            std::env::var_os(ENDPOINT_VAR),
            std::env::var_os(MAX_COPIES_VAR),
        )
    }

    fn parse(
        endpoint: Option<OsString>,
        max_copies: Option<OsString>,
    ) -> anyhow::Result<Option<Self>> {
        let Some(endpoint) = endpoint.filter(|value| !value.is_empty()) else {
            return Ok(None);
        };
        let endpoint = endpoint
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("{ENDPOINT_VAR} is not valid UTF-8"))?;
        let endpoint = canonical_endpoint(endpoint)
            .map_err(|error| anyhow::anyhow!("{ENDPOINT_VAR}={endpoint:?}: {error}"))?;
        let max_copies = match max_copies.filter(|value| !value.is_empty()) {
            None => DEFAULT_MAX_COPIES,
            Some(value) => value
                .to_str()
                .and_then(|value| value.parse::<usize>().ok())
                .filter(|value| (1..=MAX_COPIES_LIMIT).contains(value))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "{MAX_COPIES_VAR}={value:?} must be an integer from 1 to {MAX_COPIES_LIMIT}"
                    )
                })?,
        };
        Ok(Some(Self {
            endpoint,
            max_copies,
        }))
    }
}

/// Follow one connection. Returns why it ended, or `None` once stopped.
async fn follow(
    sub: &mut ReadableSocket,
    monitor: &mut ConnectionMonitor,
    state: &mut Shadow,
    capacity: usize,
    stopped: &mut oneshot::Receiver<()>,
) -> Option<&'static str> {
    loop {
        if !matches!(stopped.try_recv(), Err(TryRecvError::Empty)) {
            return None;
        }
        match monitor.drain() {
            // Drop the old socket and all queued messages on disconnect.
            Ok((true, _)) => return Some("disconnect"),
            Ok(_) => {}
            Err(error) => {
                warn!(%error, "Mooncake shadow observer lost its connection monitor");
                return Some("transport");
            }
        }
        match sub.socket().recv_multipart(zmq::DONTWAIT) {
            Ok(frames) => {
                receive(frames, state, capacity);
                // A busy publisher never returns EAGAIN.
                tokio::task::yield_now().await;
            }
            Err(zmq::Error::EAGAIN) => {
                let result = tokio::select! {
                    _ = &mut *stopped => return None,
                    result = monitor.wait() => result,
                    result = sub.wait() => result,
                };
                if let Err(error) = result {
                    warn!(%error, "Mooncake shadow observer cannot wait for events");
                    return Some("transport");
                }
            }
            Err(error) => {
                warn!(%error, "Mooncake shadow observer cannot receive");
                return Some("transport");
            }
        }
    }
}

async fn run(config: Config, mut stopped: oneshot::Receiver<()>) {
    let ctx = zmq::Context::new();
    let mut state = Shadow::default();
    state.publish_counts();
    metrics::gauge!("vllm_router_mooncake_shadow_state").set(0.0);
    let mut failures = 0u32;
    loop {
        let started = tokio::time::Instant::now();
        match ConnectionMonitor::fresh_sub(&ctx, &config.endpoint, "", None) {
            Ok((mut sub, mut monitor)) => {
                let Some(reason) = follow(
                    &mut sub,
                    &mut monitor,
                    &mut state,
                    config.max_copies,
                    &mut stopped,
                )
                .await
                else {
                    return;
                };
                state.reset(Some(reason));
                warn!(endpoint = %config.endpoint, reason, "Mooncake shadow observer reconnecting");
            }
            Err(error) => {
                warn!(%error, endpoint = %config.endpoint, "Mooncake shadow observer cannot subscribe");
            }
        }
        // Same schedule as the engine-event subscriber: back off while the
        // connection keeps failing, start over after one that lasted.
        if started.elapsed() >= Duration::from_secs(5) {
            failures = 0;
        }
        let delay = retry_backoff(failures);
        failures = failures.saturating_add(1);
        tokio::select! {
            _ = &mut stopped => return,
            _ = tokio::time::sleep(delay) => {}
        }
    }
}

/// Runs until dropped, on its own thread: a tenant clear scans the whole
/// view and a reset frees it, which must not stall request handling.
pub(crate) struct Observer {
    _stop: oneshot::Sender<()>,
}

impl Observer {
    pub(crate) fn start(config: Config) -> std::io::Result<Self> {
        info!(
            endpoint = %config.endpoint,
            max_copies = config.max_copies,
            "Observing Mooncake Store KV events in shadow mode"
        );
        metrics::gauge!("vllm_router_mooncake_shadow_capacity").set(config.max_copies as f64);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let (stop, stopped) = oneshot::channel();
        std::thread::Builder::new()
            .name("mooncake-shadow".into())
            .spawn(move || runtime.block_on(run(config, stopped)))?;
        Ok(Self { _stop: stop })
    }
}

#[cfg_attr(coverage_nightly, coverage(off))]
#[cfg(all(test, feature = "cpu", feature = "ready"))]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn event(id: u64, action: &str, tenant: &str, key: &str, medium: &str) -> Value {
        let mut value = json!({
            "event_id": id, "timestamp": 1730000000000_i64, "event_type": action,
            "backend_id": "store", "tenant_id": tenant, "dp_rank": 0,
            "model_name": null, "block_size": null, "additional_salt": null, "lora_name": null,
            "medium": null
        });
        if action != "cleared" {
            value["medium"] = json!(medium);
            value["object_key"] = json!(key);
            value["group_id"] = Value::Null;
            value["seq_hashes"] = json!([]);
            value["base_block_idx"] = Value::Null;
        }
        value
    }

    fn batch(events: &[Value]) -> Vec<u8> {
        rmp_serde::to_vec_named(&(1730000000000_i64, events, 0)).unwrap()
    }

    fn snapshot(state: &Shadow) -> (usize, usize, Option<(u64, u64)>) {
        (state.cpu.len(), state.disk.len(), state.cursor)
    }

    fn fixture() -> Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        // Produced with the upstream KVEventPublisher at Mooncake 10e9ecba.
        // The fixture wraps the unmodified three-part messages in a MsgPack array.
        let frames: Vec<(&[u8], &[u8], &[u8])> = rmp_serde::from_slice(include_bytes!(
            "../../tests/rust/fixtures/mooncake_store_frames.msgpack"
        ))
        .unwrap();
        frames
            .into_iter()
            .map(|(topic, seq, payload)| (topic.to_vec(), seq.to_vec(), payload.to_vec()))
            .collect()
    }

    const FIXTURE_COUNTS: [(usize, usize); 4] = [(1, 1), (0, 1), (1, 1), (1, 0)];

    #[test]
    fn receives_publisher_framing_over_real_zmq() {
        let context = zmq::Context::new();
        let publisher = context.socket(zmq::XPUB).unwrap();
        let subscriber = context.socket(zmq::SUB).unwrap();
        publisher.set_rcvtimeo(2000).unwrap();
        subscriber.set_rcvtimeo(2000).unwrap();
        publisher.bind("inproc://store").unwrap();
        subscriber.set_subscribe(b"").unwrap();
        subscriber.connect("inproc://store").unwrap();
        assert_eq!(publisher.recv_bytes(0).unwrap(), [1]); // subscription barrier

        let state = &mut Shadow::default();
        let send = |seq: u64, events: &[Value], state: &mut Shadow| {
            publisher
                .send_multipart([&[][..], &seq.to_be_bytes(), &batch(events)], 0)
                .unwrap();
            receive(
                subscriber.recv_multipart(0).unwrap(),
                state,
                DEFAULT_MAX_COPIES,
            );
        };
        send(
            17,
            &[
                event(90, "stored", "a", "one", "cpu"),
                event(91, "stored", "a", "one", "cpu"),
                event(92, "stored", "a", "one", "disk"),
                event(93, "stored", "b", "one", "disk"),
            ],
            state,
        );
        assert_eq!((state.cpu.len(), state.disk.len()), (1, 2));

        send(
            18,
            &[
                event(94, "removed", "a", "one", "cpu"),
                event(95, "removed", "a", "one", "cpu"),
                event(96, "cleared", "a", "", ""),
            ],
            state,
        );
        assert_eq!((state.cpu.len(), state.disk.len()), (0, 1));
        assert!(state
            .disk
            .contains(&("store".into(), "b".into(), "one".into())));

        send(20, &[event(103, "stored", "c", "two", "cpu")], state);
        assert_eq!((state.cpu.len(), state.disk.len()), (1, 0)); // lost cross-tenant removal
        send(1, &[event(1, "stored", "d", "three", "disk")], state);
        assert_eq!((state.cpu.len(), state.disk.len()), (0, 1)); // publisher restarted

        publisher
            .send_multipart([&[][..], &[1], &batch(&[])], 0)
            .unwrap();
        receive(
            subscriber.recv_multipart(0).unwrap(),
            state,
            DEFAULT_MAX_COPIES,
        );
        assert_eq!(snapshot(state), (0, 0, None));
    }

    #[test]
    fn reads_frames_emitted_by_mooncake_store() {
        let frames = fixture();
        assert_eq!(frames.len(), FIXTURE_COUNTS.len());
        let mut state = Shadow::default();
        for ((topic, sequence, payload), counts) in frames.into_iter().zip(FIXTURE_COUNTS) {
            assert!(topic.is_empty());
            let sequence = u64::from_be_bytes(sequence.try_into().unwrap());
            state.apply(sequence, &payload, DEFAULT_MAX_COPIES);
            assert_eq!((state.cpu.len(), state.disk.len()), counts);
        }
    }

    #[test]
    fn rejects_whole_batch_on_capacity_or_ambiguous_removal() {
        let state = &mut Shadow::default();
        let stored = event(1, "stored", "", "key", "cpu");
        state.apply(1, &batch(std::slice::from_ref(&stored)), 1);
        state.apply(
            2,
            &batch(&[
                event(2, "stored", "", "key", "cpu"),
                event(3, "stored", "", "other", "cpu"),
            ]),
            1,
        );
        assert!(state.cursor.is_none() && state.cpu.is_empty());
        let mut bad = event(2, "removed", "", "key", "cpu");
        bad.as_object_mut().unwrap().remove("object_key");
        state.apply(4, &batch(&[stored, bad]), 1);
        assert!(state.cursor.is_none() && state.cpu.is_empty());
    }

    #[test]
    fn repeated_store_at_capacity_keeps_the_view() {
        // The subscriber guide asks for repeated `stored` to be idempotent, so a
        // full view that re-announces an existing copy must not be thrown away.
        let state = &mut Shadow::default();
        state.apply(1, &batch(&[event(1, "stored", "t", "key", "cpu")]), 1);
        assert_eq!(snapshot(state), (1, 0, Some((1, 1))));
        state.apply(2, &batch(&[event(2, "stored", "t", "key", "cpu")]), 1);
        assert_eq!(snapshot(state), (1, 0, Some((2, 2))));
    }

    #[test]
    fn invalid_batches_reset_instead_of_partial_apply() {
        let mut other_rank = event(2, "stored", "a", "key", "cpu");
        other_rank["dp_rank"] = json!(1);
        let mut long_tenant = event(2, "stored", "a", "key", "cpu");
        long_tenant["tenant_id"] = json!("t".repeat(MAX_SCOPE_BYTES + 1));
        let mut long_key = event(2, "stored", "a", "key", "cpu");
        long_key["object_key"] = json!("k".repeat(MAX_KEY_BYTES + 1));
        let mut stray_key = event(2, "cleared", "a", "", "");
        stray_key["object_key"] = json!("key");
        let mut trailing = batch(&[event(2, "stored", "a", "key", "cpu")]);
        trailing.push(0);
        let mut after_store = event(3, "stored", "a", "key", "cpu");
        after_store["dp_rank"] = json!(1);
        let mut no_medium = event(2, "stored", "a", "key", "cpu");
        no_medium["medium"] = Value::Null;
        let cases: [(Vec<u8>, &str); 9] = [
            (
                batch(&[
                    event(3, "stored", "a", "key", "cpu"),
                    event(2, "stored", "a", "key", "cpu"),
                ]),
                "event_order",
            ),
            (batch(&[other_rank]), "scope"),
            (batch(&[long_tenant]), "scope"),
            (batch(&[long_key]), "object_key"),
            (batch(&[event(2, "stored", "a", "", "cpu")]), "object_key"),
            (batch(&[stray_key]), "payload"),
            (trailing, "payload"),
            (batch(&[no_medium]), "medium"),
            // The valid store before the bad event must be rolled back as well.
            (
                batch(&[event(2, "stored", "a", "fresh", "cpu"), after_store]),
                "scope",
            ),
        ];
        for (data, reason) in cases {
            let state = &mut Shadow::default();
            state.apply(
                1,
                &batch(&[event(1, "stored", "a", "key", "cpu")]),
                DEFAULT_MAX_COPIES,
            );
            assert_eq!(snapshot(state), (1, 0, Some((1, 1))));
            assert_eq!(
                state.observe(2, &data, DEFAULT_MAX_COPIES),
                Err(reason),
                "{reason}"
            );
            state.apply(2, &data, DEFAULT_MAX_COPIES);
            assert_eq!(snapshot(state), (0, 0, None), "{reason}");
        }
    }

    #[test]
    fn malformed_framing_resets_the_view() {
        let context = zmq::Context::new();
        let publisher = context.socket(zmq::XPUB).unwrap();
        let subscriber = context.socket(zmq::SUB).unwrap();
        publisher.set_rcvtimeo(2000).unwrap();
        subscriber.set_rcvtimeo(2000).unwrap();
        publisher.bind("inproc://store-framing").unwrap();
        subscriber.set_subscribe(b"").unwrap();
        subscriber.connect("inproc://store-framing").unwrap();
        assert_eq!(publisher.recv_bytes(0).unwrap(), [1]); // subscription barrier

        let state = &mut Shadow::default();
        state.apply(
            7,
            &batch(&[event(1, "stored", "t", "k", "cpu")]),
            DEFAULT_MAX_COPIES,
        );
        let seq = 8u64.to_be_bytes();
        let short = [1u8];
        let valid = batch(&[event(2, "stored", "t", "k2", "cpu")]);
        let empty: &[u8] = b"";
        let topic: &[u8] = b"topic";
        let extra: &[u8] = b"extra";
        let mut frames: Vec<Vec<&[u8]>> = vec![
            vec![topic, &seq, &valid],        // topic is not empty
            vec![empty, &seq],                // no payload frame
            vec![empty, &short, &valid],      // sequence frame is not 8 bytes
            vec![empty, &seq, &valid, extra], // trailing frame
        ];
        for parts in frames.drain(..) {
            publisher.send_multipart(parts, 0).unwrap();
            receive(
                subscriber.recv_multipart(0).unwrap(),
                state,
                DEFAULT_MAX_COPIES,
            );
            assert_eq!(snapshot(state), (0, 0, None));
        }
        // A well-formed message after the malformed ones rebuilds the view.
        publisher.send_multipart([empty, &seq, &valid], 0).unwrap();
        receive(
            subscriber.recv_multipart(0).unwrap(),
            state,
            DEFAULT_MAX_COPIES,
        );
        assert_eq!(snapshot(state), (1, 0, Some((8, 2))));
    }

    fn rendered(handle: &metrics_exporter_prometheus::PrometheusHandle, needle: &str) -> String {
        handle
            .render()
            .lines()
            .find(|line| line.starts_with(needle))
            .unwrap_or_else(|| panic!("{needle} missing from the exported metrics"))
            .to_owned()
    }

    #[test]
    fn exported_metrics_follow_the_view() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            let line = |needle: &str| rendered(&handle, needle);
            let cpu = r#"vllm_router_mooncake_shadow_copies{medium="cpu"}"#;
            let disk = r#"vllm_router_mooncake_shadow_copies{medium="disk"}"#;
            let state = "vllm_router_mooncake_shadow_state";
            let total = "vllm_router_mooncake_shadow_events_total";
            let sequence_gauge = "vllm_router_mooncake_shadow_sequence";
            let timestamp = "vllm_router_mooncake_shadow_last_batch_timestamp_seconds";
            let sequence = r#"vllm_router_mooncake_shadow_invalidations_total{reason="sequence"}"#;
            let object_key =
                r#"vllm_router_mooncake_shadow_invalidations_total{reason="object_key"}"#;

            let view = &mut Shadow::default();
            view.publish_counts();
            metrics::gauge!("vllm_router_mooncake_shadow_state").set(0.0);
            assert_eq!(line(state), format!("{state} 0"));
            assert_eq!(line(cpu), format!("{cpu} 0"));

            view.apply(
                1,
                &batch(&[
                    event(1, "stored", "t", "k", "cpu"),
                    event(2, "stored", "t", "k", "disk"),
                ]),
                DEFAULT_MAX_COPIES,
            );
            assert_eq!(line(cpu), format!("{cpu} 1"));
            assert_eq!(line(disk), format!("{disk} 1"));
            assert_eq!(line(state), format!("{state} 1"));
            assert_eq!(line(total), format!("{total} 2"));
            assert_eq!(line(sequence_gauge), format!("{sequence_gauge} 1"));
            assert_eq!(line(timestamp), format!("{timestamp} 1730000000"));

            // A gap drops the earlier copies before the new batch lands and is
            // counted by reason.
            view.apply(
                3,
                &batch(&[event(3, "stored", "t", "k2", "cpu")]),
                DEFAULT_MAX_COPIES,
            );
            assert_eq!(line(cpu), format!("{cpu} 1"));
            assert_eq!(line(disk), format!("{disk} 0"));
            assert_eq!(line(total), format!("{total} 3"));
            assert_eq!(line(sequence), format!("{sequence} 1"));
            assert_eq!(line(sequence_gauge), format!("{sequence_gauge} 3"));

            // A rejected batch leaves the view invalidated until a valid batch
            // arrives; the last accepted batch is still reported.
            let mut bad = event(4, "removed", "t", "k2", "cpu");
            bad.as_object_mut().unwrap().remove("object_key");
            view.apply(4, &batch(&[bad]), DEFAULT_MAX_COPIES);
            assert_eq!(line(state), format!("{state} 2"));
            assert_eq!(line(cpu), format!("{cpu} 0"));
            assert_eq!(line(object_key), format!("{object_key} 1"));
            assert_eq!(line(sequence_gauge), format!("{sequence_gauge} 3"));
        });
    }

    #[test]
    fn one_batch_counts_one_invalidation() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            let count = |reason: &str| {
                let needle = format!(
                    r#"vllm_router_mooncake_shadow_invalidations_total{{reason="{reason}"}}"#
                );
                handle
                    .render()
                    .lines()
                    .find(|line| line.starts_with(&needle))
                    .map_or(0, |line| line.rsplit(' ').next().unwrap().parse().unwrap())
            };
            let view = &mut Shadow::default();
            view.apply(1, &batch(&[event(1, "stored", "t", "k", "cpu")]), 1);

            // Gap, then a store past capacity in the same batch.
            view.apply(
                3,
                &batch(&[
                    event(3, "stored", "t", "a", "cpu"),
                    event(4, "stored", "t", "b", "cpu"),
                ]),
                1,
            );
            assert_eq!(snapshot(view), (0, 0, None));
            assert_eq!((count("sequence"), count("capacity")), (1, 0));

            // Gap and a malformed event: the batch is rejected before the gap
            // is looked at, so only the malformed event is counted.
            view.apply(5, &batch(&[event(5, "stored", "t", "k", "cpu")]), 1);
            let mut bad = event(7, "removed", "t", "k", "cpu");
            bad.as_object_mut().unwrap().remove("object_key");
            view.apply(7, &batch(&[bad.clone()]), 1);
            assert_eq!(snapshot(view), (0, 0, None));
            assert_eq!((count("sequence"), count("object_key")), (1, 1));

            // With no view left, a rejected batch is still one invalidation.
            view.apply(8, &batch(&[bad]), 1);
            assert_eq!((count("sequence"), count("object_key")), (1, 2));
        });
    }

    #[test]
    fn config_reads_the_opt_in() {
        let parse = |endpoint: Option<&str>, copies: Option<&str>| {
            Config::parse(endpoint.map(Into::into), copies.map(Into::into))
        };
        assert!(parse(None, None).unwrap().is_none());
        // `VAR=${VALUE:-}` in a unit file must not take the router down.
        assert!(parse(Some(""), Some("5")).unwrap().is_none());

        let config = parse(Some("tcp://127.0.0.1:5557/"), None).unwrap().unwrap();
        assert_eq!(config.endpoint, "tcp://127.0.0.1:5557");
        assert_eq!(config.max_copies, DEFAULT_MAX_COPIES);
        let config = parse(Some("tcp://store:5557"), Some("100"))
            .unwrap()
            .unwrap();
        assert_eq!(
            (config.endpoint.as_str(), config.max_copies),
            ("tcp://store:5557", 100)
        );
        assert_eq!(
            parse(Some("tcp://store:5557"), Some(""))
                .unwrap()
                .unwrap()
                .max_copies,
            DEFAULT_MAX_COPIES
        );

        for endpoint in ["not-a-url", "http://127.0.0.1:9", "tcp://store", " "] {
            let error = parse(Some(endpoint), None).err().unwrap().to_string();
            assert!(error.starts_with(ENDPOINT_VAR), "{endpoint}: {error}");
        }
        let limit = (MAX_COPIES_LIMIT + 1).to_string();
        for copies in ["0", "-1", "many", limit.as_str()] {
            let error = parse(Some("tcp://store:5557"), Some(copies))
                .err()
                .unwrap()
                .to_string();
            assert!(error.starts_with(MAX_COPIES_VAR), "{copies}: {error}");
        }
    }

    async fn eventually(what: &str, mut check: impl FnMut() -> bool) {
        for _ in 0..500 {
            if check() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("timed out waiting for {what}");
    }

    #[tokio::test]
    async fn observer_follows_a_tcp_publisher_across_restarts() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let has = |line: &str| handle.render().lines().any(|rendered| rendered == line);
        let copies = |(cpu, disk): (usize, usize)| {
            has(&format!(
                r#"vllm_router_mooncake_shadow_copies{{medium="cpu"}} {cpu}"#
            )) && has(&format!(
                r#"vllm_router_mooncake_shadow_copies{{medium="disk"}} {disk}"#
            ))
        };

        let context = zmq::Context::new();
        let bind = |endpoint: &str| {
            let publisher = context.socket(zmq::XPUB).unwrap();
            publisher.set_linger(0).unwrap();
            publisher.bind(endpoint).unwrap();
            publisher
        };
        let publisher = bind("tcp://127.0.0.1:*");
        let endpoint = publisher.get_last_endpoint().unwrap().unwrap();
        let config = Config::parse(Some(endpoint.clone().into()), Some("8".into()))
            .unwrap()
            .unwrap();
        let (stop, stopped) = oneshot::channel();
        let task = tokio::spawn(run(config, stopped));

        eventually("the subscription", || {
            publisher.recv_bytes(zmq::DONTWAIT).is_ok()
        })
        .await;
        assert!(has("vllm_router_mooncake_shadow_state 0"));
        for ((topic, sequence, payload), counts) in fixture().into_iter().zip(FIXTURE_COUNTS) {
            publisher
                .send_multipart([topic, sequence, payload], 0)
                .unwrap();
            eventually("the fixture batch", || copies(counts)).await;
        }
        assert!(has("vllm_router_mooncake_shadow_state 1"));

        // The publisher goes away: the view is dropped, not left at state 1.
        drop(publisher);
        eventually("the disconnect reset", || {
            has(r#"vllm_router_mooncake_shadow_invalidations_total{reason="disconnect"} 1"#)
        })
        .await;
        assert!(has("vllm_router_mooncake_shadow_state 2") && copies((0, 0)));

        // A restarted publisher on the same endpoint is picked up again.
        let publisher = bind(&endpoint);
        eventually("the resubscription", || {
            publisher.recv_bytes(zmq::DONTWAIT).is_ok()
        })
        .await;
        publisher
            .send_multipart(
                [
                    &[][..],
                    &1u64.to_be_bytes(),
                    &batch(&[event(1, "stored", "t", "k", "disk")]),
                ],
                0,
            )
            .unwrap();
        eventually("the first batch after restart", || {
            copies((0, 1)) && has("vllm_router_mooncake_shadow_state 1")
        })
        .await;

        drop(stop);
        tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .expect("the observer stops when its handle is dropped")
            .unwrap();
    }
}
