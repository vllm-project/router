//! Project Mooncake Master object events into the existing hash-page index.

mod placement;
pub(crate) use placement::StoreDiskContinuation;

use parking_lot::Mutex;
use serde::{de::IgnoredAny, Deserialize};
use std::collections::HashMap;
use std::sync::{Arc, Once, Weak};
use std::time::Duration;

use super::transport::{ConnectionMonitor, ReadableSocket};
use crate::kv_index::layout::PoolAccess;
use crate::kv_index::request_hash::SequenceHash;
use crate::kv_index::source::discovery::StoreIndexPin;
use crate::kv_index::storage::source_transaction::StreamControl;
use crate::kv_index::storage::{IndexBatch, PageWriteError};
use crate::kv_index::{next_owner_incarnation, KvBlockIndexer, ResidencyOwner, StorageTier};

pub(crate) struct PoolSource {
    pub(in crate::kv_index) owner: ResidencyOwner,
    pub(in crate::kv_index) control: Arc<StreamControl>,
    pub(in crate::kv_index) namespace: Option<String>,
    pub(in crate::kv_index) access: PoolAccess,
    index: Arc<KvBlockIndexer>,
    max_entries: usize,
    capacity_warning: Once,
}

// Each vector entry represents one required object and its readable media.
type ChunkCoverage = HashMap<(u32, SequenceHash), Vec<u8>>;

const RAM: u8 = 1;
const DISK: u8 = 2;
const POLL: Duration = Duration::from_secs(1);
const STORE_RECEIVE_HWM: i32 = 16_384;
const PROJECTION_IDLE_TTL: Duration = Duration::from_secs(60);

#[derive(Deserialize)]
struct EventFields {
    backend_id: String,
    tenant_id: String,
    object_key: Option<String>,
    medium: Option<String>,
}

#[derive(Deserialize)]
#[serde(tag = "event_type", rename_all = "lowercase")]
enum StoreEvent {
    Stored(EventFields),
    Removed(EventFields),
    Cleared(EventFields),
    #[serde(other)]
    Unknown,
}

fn decode_batch(
    payload: &[u8],
) -> Result<(Option<u64>, Vec<StoreEvent>), rmp_serde::decode::Error> {
    let mut decoder = rmp_serde::Deserializer::new(std::io::Cursor::new(payload));
    // The publisher timestamp is diagnostic only. An unfamiliar timestamp
    // must not cause an otherwise valid batch to invalidate Store coverage.
    let (timestamp_ms, events, _): (rmpv::Value, Vec<StoreEvent>, IgnoredAny) =
        Deserialize::deserialize(&mut decoder)?;
    if decoder.position() != payload.len() as u64 {
        return Err(rmp_serde::decode::Error::Syntax(
            "trailing bytes after Mooncake event batch".into(),
        ));
    }
    Ok((timestamp_ms.as_u64(), events))
}

fn record_event(result: &'static str) {
    metrics::counter!("vllm_router_mooncake_events_total", "result" => result).increment(1);
}

fn record_batch(timestamp_ms: u64, seq: u64) {
    let timestamp = metrics::gauge!("vllm_router_mooncake_last_batch_timestamp_seconds");
    let sequence = metrics::gauge!("vllm_router_mooncake_last_batch_sequence");

    // Colocated and P/D subscribers share these gauges. Serialize just the two
    // writes so they cannot leave a timestamp and sequence from different batches.
    static WRITERS: Mutex<()> = Mutex::new(());
    let _guard = WRITERS.lock();
    timestamp.set(timestamp_ms as f64 / 1000.0);
    sequence.set(seq as f64);
}

struct PoolProjection {
    source: Arc<PoolSource>,
    chunks: ChunkCoverage,
    idle_since: Option<tokio::time::Instant>,
    _index_pin: Option<StoreIndexPin>,
}

struct AdapterState {
    sources: Vec<PoolProjection>,
    reported_coverage: [usize; 2],
    idle_ttl: Duration,
}

impl Default for AdapterState {
    fn default() -> Self {
        Self {
            sources: Vec::new(),
            reported_coverage: [0; 2],
            idle_ttl: PROJECTION_IDLE_TTL,
        }
    }
}

// Debug binaries can shorten process-level acceptance tests. Release builds
// never read this environment variable and retain the production TTL.
#[cfg(debug_assertions)]
fn test_idle_ttl(value: Option<&str>) -> Result<Duration, String> {
    match value {
        None => Ok(PROJECTION_IDLE_TTL),
        Some(value) => value
            .parse::<u64>()
            .ok()
            .filter(|seconds| (1..=PROJECTION_IDLE_TTL.as_secs()).contains(seconds))
            .map(Duration::from_secs)
            .ok_or_else(|| {
                "VLLM_ROUTER_TEST_MOONCAKE_IDLE_TTL_SECS must be an integer from 1 to 60".into()
            }),
    }
}

impl AdapterState {
    fn expire_idle(&mut self, now: tokio::time::Instant) {
        self.sources.retain_mut(|projection| {
            let source = &projection.source;
            // The adapter has one reference; worker bindings retain the others.
            if Arc::strong_count(source) != 1 {
                projection.idle_since = None;
                return true;
            }
            let since = *projection.idle_since.get_or_insert(now);
            if now.duration_since(since) < self.idle_ttl {
                return true;
            }
            source
                .index
                .retire_source(&source.owner.source, source.owner.dp_rank);
            false
        });
    }

    fn report_coverage(&mut self) {
        let (visible, chunks) = self
            .sources
            .iter()
            .fold((0, 0), |(visible, count), projection| {
                (
                    visible + usize::from(projection.source.control.generation() != 0),
                    count + projection.chunks.len(),
                )
            });
        let totals = [visible, chunks];
        let gauges = [
            metrics::gauge!("vllm_router_mooncake_pools", "state" => "visible"),
            metrics::gauge!("vllm_router_mooncake_chunks"),
        ];
        // A process can host both a colocated and a P/D supervisor.
        for (gauge, (old, new)) in gauges
            .into_iter()
            .zip(self.reported_coverage.into_iter().zip(totals))
        {
            gauge.increment(new as f64 - old as f64);
        }
        self.reported_coverage = totals;
    }
}

#[derive(Default)]
pub(crate) struct MooncakeKvEventAdapter {
    state: Mutex<AdapterState>,
}

impl MooncakeKvEventAdapter {
    pub(crate) fn start(endpoint: &str, context: Arc<zmq::Context>) -> Result<Arc<Self>, String> {
        let first = ConnectionMonitor::fresh_sub(&context, endpoint, "", Some(STORE_RECEIVE_HWM))
            .map_err(|error| error.to_string())?;
        #[cfg(debug_assertions)]
        let idle_ttl = test_idle_ttl(
            std::env::var("VLLM_ROUTER_TEST_MOONCAKE_IDLE_TTL_SECS")
                .ok()
                .as_deref(),
        )?;
        #[cfg(not(debug_assertions))]
        let idle_ttl = PROJECTION_IDLE_TTL;
        let adapter = Arc::new(Self {
            state: Mutex::new(AdapterState {
                idle_ttl,
                ..AdapterState::default()
            }),
        });
        tokio::spawn(Self::subscribe(
            Arc::downgrade(&adapter),
            context,
            endpoint.to_owned(),
            first,
        ));
        Ok(adapter)
    }

    pub(crate) fn register(
        self: &Arc<Self>,
        mut access: PoolAccess,
        index: Arc<KvBlockIndexer>,
        namespace: Option<String>,
        max_entries: usize,
        index_pin: Option<StoreIndexPin>,
    ) -> Result<Arc<PoolSource>, String> {
        if access.data_master.trim().is_empty()
            || access.backend_id.trim().is_empty()
            || access.tenant_id.trim().is_empty()
            || access.groups.is_empty()
            || max_entries == 0
        {
            return Err("incomplete Mooncake pool declaration".into());
        }
        access.groups.sort_by_key(|group| group.group_idx);
        if access
            .groups
            .windows(2)
            .any(|pair| pair[0].group_idx == pair[1].group_idx)
        {
            return Err("duplicate Mooncake group".into());
        }
        let mut prefixes = std::collections::HashSet::new();
        for group in &mut access.groups {
            if group.chunk_tokens == 0 || group.object_prefixes.is_empty() {
                return Err("missing Mooncake chunk size or object prefixes".into());
            }
            group.object_prefixes.sort_unstable();
            for prefix in &group.object_prefixes {
                if !prefix.ends_with('@') || prefix.len() < 2 || !prefixes.insert(prefix.clone()) {
                    return Err("invalid or duplicate Mooncake object prefix".into());
                }
            }
        }

        let mut state = self.state.lock();
        for projection in &mut state.sources {
            let source = &projection.source;
            if source.access.conflicts_with(&access) {
                return Err("one Mooncake backend/tenant maps to multiple data Masters".into());
            }
            if Arc::ptr_eq(&source.index, &index)
                && source.namespace == namespace
                && source.access == access
            {
                projection.idle_since = None;
                return Ok(source.clone());
            }
        }
        let incarnation = next_owner_incarnation();
        let slot = u32::try_from(incarnation).map_err(|_| "Mooncake index address exhausted")?;
        let source = Arc::new(PoolSource {
            owner: ResidencyOwner {
                source: "".into(),
                dp_rank: slot,
                incarnation,
            },
            control: Arc::default(),
            namespace,
            access,
            index,
            max_entries,
            capacity_warning: Once::new(),
        });
        tracing::debug!(slot, "registered Mooncake pool source");
        state.sources.push(PoolProjection {
            source: source.clone(),
            chunks: HashMap::new(),
            idle_since: None,
            _index_pin: index_pin,
        });
        state.report_coverage();
        Ok(source)
    }

    fn maintain(&self) {
        let mut state = self.state.lock();
        state.expire_idle(tokio::time::Instant::now());
        state.report_coverage();
    }

    async fn subscribe(
        adapter: Weak<Self>,
        context: Arc<zmq::Context>,
        endpoint: String,
        first: (ReadableSocket, ConnectionMonitor),
    ) {
        let mut sockets = Some(first);
        let mut checks = tokio::time::interval(POLL);
        loop {
            if sockets.is_none() {
                // Back off before reconnecting, including after invalid frames.
                tokio::time::sleep(POLL).await;
            }
            if adapter.strong_count() == 0 {
                return;
            }
            let (mut socket, mut monitor) = match sockets.take() {
                Some(initial) => initial,
                None => match ConnectionMonitor::fresh_sub(
                    &context,
                    &endpoint,
                    "",
                    Some(STORE_RECEIVE_HWM),
                ) {
                    Ok(pair) => pair,
                    Err(error) => {
                        tracing::warn!(%error, "could not subscribe to Mooncake event publisher");
                        if let Some(adapter) = adapter.upgrade() {
                            adapter.maintain();
                        } else {
                            return;
                        }
                        continue;
                    }
                },
            };
            // The wire cursor covers every batch on this connection, across all tenants.
            let mut expected = None;
            let reason = loop {
                if adapter.strong_count() == 0 {
                    return;
                }
                let ready = tokio::select! {
                    biased;
                    _ = checks.tick() => {
                        if let Some(adapter) = adapter.upgrade() {
                            adapter.maintain();
                        }
                        continue;
                    },
                    ready = monitor.wait() => ready,
                    ready = socket.wait() => ready,
                };
                // Data can wake before a polling monitor checks for disconnects.
                if ready.is_err() {
                    break "socket readiness error";
                }
                if !matches!(monitor.drain(), Ok((false, _))) {
                    break "publisher disconnected or socket monitor failed";
                }
                if !Self::drain_live(&adapter, &socket, &mut expected) {
                    break "invalid event framing or sequence";
                }
                // Bound the work per wakeup and let another subscriber or request run.
                tokio::task::yield_now().await;
            };
            let Some(adapter) = adapter.upgrade() else {
                return;
            };
            record_event("stream_reset");
            adapter.invalidate();
            tracing::warn!(
                endpoint,
                reason,
                "reset Mooncake subscription and discarded Store coverage"
            );
            // Reconnect with a fresh socket so queued events from this one cannot leak.
        }
    }

    fn drain_live(
        adapter: &Weak<Self>,
        socket: &ReadableSocket,
        expected: &mut Option<u64>,
    ) -> bool {
        let Some(adapter) = adapter.upgrade() else {
            return false;
        };
        for _ in 0..64 {
            let frames = match socket.socket().recv_multipart(zmq::DONTWAIT) {
                Ok(frames) => frames,
                Err(zmq::Error::EAGAIN) => return true,
                Err(_) => return false,
            };
            let [topic, seq, payload] = frames.as_slice() else {
                return false;
            };
            let Ok(seq) = <[u8; 8]>::try_from(seq.as_slice()) else {
                return false;
            };
            let seq = u64::from_be_bytes(seq);
            if !topic.is_empty() || seq == u64::MAX {
                return false;
            }
            if expected.is_some_and(|next| seq < next) {
                return false;
            }
            let gap = expected.is_some_and(|next| seq > next);
            if gap {
                record_event("sequence_gap");
                adapter.invalidate();
                if let Ok(now) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                {
                    metrics::gauge!("vllm_router_mooncake_last_gap_timestamp_seconds")
                        .set(now.as_secs_f64());
                }
                tracing::warn!("Mooncake event sequence gap, discarded prior Store coverage");
            }
            *expected = Some(seq + 1);
            let (timestamp_ms, events) = match decode_batch(payload) {
                Ok(batch) => batch,
                Err(error) => {
                    record_event("invalid_batch");
                    if !gap {
                        adapter.invalidate();
                    }
                    tracing::warn!(%error, "invalid Mooncake event batch, discarded prior Store coverage");
                    continue;
                }
            };
            adapter.apply(seq, events);
            if let Some(ms) = timestamp_ms {
                record_batch(ms, seq);
            }
        }
        true
    }

    fn invalidate(&self) {
        let mut state = self.state.lock();
        for projection in &mut state.sources {
            if projection.source.control.generation() != 0 {
                projection.source.invalidate();
                projection.chunks = HashMap::new();
            }
        }
    }

    fn apply(&self, seq: u64, events: impl IntoIterator<Item = StoreEvent>) {
        let events = events
            .into_iter()
            .filter_map(|event| {
                let (fields, stored) = match event {
                    StoreEvent::Stored(fields) => (fields, true),
                    StoreEvent::Removed(fields) => (fields, false),
                    StoreEvent::Cleared(fields) => return Some((fields, None)),
                    StoreEvent::Unknown => {
                        record_event("unknown_type");
                        tracing::debug!("ignoring an unknown Mooncake event type");
                        return None;
                    }
                };
                let medium = match fields.medium.as_deref() {
                    Some("cpu") => RAM,
                    Some("disk") => DISK,
                    medium => {
                        static WARN_UNKNOWN: Once = Once::new();
                        record_event("unknown_medium");
                        WARN_UNKNOWN.call_once(|| {
                            tracing::warn!(?medium, "Mooncake Store reported an unknown medium");
                        });
                        if stored {
                            return None;
                        }
                        RAM | DISK
                    }
                };
                Some((fields, Some((stored, medium))))
            })
            .collect::<Vec<_>>();
        if events.is_empty() {
            return;
        }
        let mut state = self.state.lock();
        for PoolProjection { source, chunks, .. } in &mut state.sources {
            let mut events = events
                .iter()
                .filter(|(fields, _)| {
                    fields.backend_id == source.access.backend_id
                        && fields.tenant_id == source.access.tenant_id
                })
                .peekable();
            if events.peek().is_none() {
                continue;
            }
            let target = source.owner.target();
            source.index.with_stream_batch(
                &target,
                &source.owner,
                &source.control,
                |state, batch| {
                    let mut withdrawn = false;
                    for (fields, update) in events {
                        if let Some(update) = *update {
                            match source.apply_object(chunks, batch, fields, update) {
                                Ok(removed) => {
                                    withdrawn |= removed;
                                    continue;
                                }
                                Err(()) => {
                                    record_event("invalid_object_event");
                                    tracing::warn!(
                                        "invalid Mooncake object event, discarded pool coverage"
                                    );
                                }
                            }
                        } else {
                            tracing::debug!(
                                slot = target.dp_rank,
                                seq,
                                "Mooncake pool received tenant clear"
                            );
                        }
                        chunks.clear();
                        batch.clear_owner_exact(&source.owner);
                        state.reset(None, false);
                    }
                    // Store has no replay. Only objects observed since the last
                    // reset can contribute to a complete restore.
                    let visible = !chunks.is_empty();
                    if state.visible() != visible {
                        state.reset(None, visible);
                    } else if withdrawn && visible {
                        state.bump_generation();
                    }
                },
            );
        }
    }
}

impl Drop for MooncakeKvEventAdapter {
    fn drop(&mut self) {
        self.invalidate();
        let state = self.state.get_mut();
        state.sources.clear();
        state.report_coverage();
    }
}

impl PoolSource {
    fn report_capacity(&self) {
        record_event("capacity");
        self.capacity_warning.call_once(|| {
            tracing::warn!(
                backend = %self.access.backend_id,
                tenant = %self.access.tenant_id,
                limit = self.max_entries,
                "Mooncake pool capacity reached, skipping new coverage"
            );
        });
    }

    fn invalidate(&self) {
        self.index.with_stream_batch(
            &self.owner.target(),
            &self.owner,
            &self.control,
            |state, batch| {
                batch.clear_owner_exact(&self.owner);
                state.reset(None, false);
            },
        );
    }

    fn apply_object(
        &self,
        chunks: &mut ChunkCoverage,
        batch: &mut IndexBatch<'_>,
        fields: &EventFields,
        (stored, medium): (bool, u8),
    ) -> Result<bool, ()> {
        let key = fields.object_key.as_deref().ok_or(())?;
        let Some((prefix, suffix)) = key.rsplit_once('@') else {
            return Ok(false);
        };
        let prefix = &key[..prefix.len() + 1];
        let Some((group, slot)) = self.access.groups.iter().find_map(|group| {
            group
                .object_prefixes
                .iter()
                .position(|declared| declared == prefix)
                .map(|slot| (group, slot))
        }) else {
            return Ok(false);
        };
        let Some(hash) = decode_hash(suffix) else {
            record_event("noncanonical_object_key");
            tracing::debug!("ignoring a Mooncake key outside the connector's hash format");
            return Ok(false);
        };
        let id = (group.group_idx, hash);
        if !chunks.contains_key(&id) {
            if !stored {
                return Ok(false);
            }
            if chunks.len() >= self.max_entries {
                self.report_capacity();
                return Ok(false);
            }
        }
        let media = chunks
            .entry(id)
            .or_insert_with(|| vec![0; group.object_prefixes.len()]);
        let before = complete_tiers(media, self.access.allow_mixed_media);
        if stored {
            media[slot] |= medium;
        } else {
            media[slot] &= !medium;
        }
        let after = complete_tiers(media, self.access.allow_mixed_media);
        if media.iter().all(|bits| *bits == 0) {
            chunks.remove(&id);
        }
        for (mask, tier) in [(RAM, StorageTier::External), (DISK, StorageTier::Disk)] {
            match (before & mask != 0, after & mask != 0) {
                (true, false) => {
                    // Only propagate errors. Mooncake reports its own event outcomes
                    // and does not contribute to worker KV event warnings.
                    batch
                        .remove_hash_pages(&self.owner, group.group_idx, tier, &[hash], false)
                        .map_err(|_| ())?;
                }
                (false, true) => {
                    let result = batch.store_hash_pages(
                        &self.owner,
                        group.group_idx,
                        tier,
                        self.namespace.as_deref(),
                        &[hash],
                        false,
                        self.max_entries,
                    );
                    if result == Err(PageWriteError::Capacity) {
                        self.report_capacity();
                        chunks.remove(&id);
                        // A previous tier update in this batch may have succeeded.
                        for tier in [StorageTier::External, StorageTier::Disk] {
                            batch
                                .remove_hash_pages(
                                    &self.owner,
                                    group.group_idx,
                                    tier,
                                    &[hash],
                                    false,
                                )
                                .map_err(|_| ())?;
                        }
                        return Ok(true);
                    }
                    result.map_err(|_| ())?;
                }
                _ => {}
            }
        }
        tracing::trace!(
            group = group.group_idx,
            before,
            after,
            "applied Mooncake object event"
        );
        Ok(before & !after != 0)
    }
}

/// A disk-assisted chunk can contain RAM objects. The chunk still needs a disk read.
fn complete_tiers(media: &[u8], allow_mixed_media: bool) -> u8 {
    if media.contains(&0) {
        return 0;
    }
    let ram = media.iter().all(|bits| bits & RAM != 0);
    let disk = if allow_mixed_media {
        media.iter().any(|bits| bits & DISK != 0)
    } else {
        media.iter().all(|bits| bits & DISK != 0)
    };
    (if ram { RAM } else { 0 }) | (if disk { DISK } else { 0 })
}

fn decode_hash(hex: &str) -> Option<SequenceHash> {
    let mut result = SequenceHash::default();
    if hex.len() != result.len() * 2
        || !hex
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    {
        return None;
    }
    for (i, slot) in result.iter_mut().enumerate() {
        *slot = u8::from_str_radix(hex.get(i * 2..i * 2 + 2)?, 16).ok()?;
    }
    Some(result)
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::kv_index::layout::{CacheGroup, GroupRule, PoolGroup};
    use crate::kv_index::routing_provider::WorkerLayoutGrant;
    use crate::kv_index::source::test_support::full_attention_pool;
    use crate::kv_index::{RequestHashCache, RoutableTarget, SourceBinding};
    use std::sync::atomic::AtomicBool;
    use StoreEvent::{Cleared, Removed, Stored};

    fn access(chunk_tokens: u32) -> PoolAccess {
        let mut pool = full_attention_pool("pool:50051", "tenant", 0, chunk_tokens);
        pool.backend_id = "test".into();
        pool.allow_mixed_media = true;
        pool.groups[0].object_prefixes = vec!["a@".into(), "b@".into()];
        pool
    }

    fn event(
        kind: fn(EventFields) -> StoreEvent,
        prefix: &str,
        hash: SequenceHash,
        medium: &str,
    ) -> StoreEvent {
        let hex: String = hash.iter().map(|b| format!("{b:02x}")).collect();
        kind(EventFields {
            backend_id: "test".into(),
            tenant_id: "tenant".into(),
            object_key: Some(format!("{prefix}@{hex}")),
            medium: Some(medium.into()),
        })
    }

    #[test]
    fn pool_rejects_missing_delimiters_and_duplicate_shard_prefixes() {
        let adapter = Arc::new(MooncakeKvEventAdapter::default());
        for prefixes in [vec!["ab"], vec!["@"], vec!["a@", "a@"]] {
            let mut layout = access(16);
            layout.groups[0].object_prefixes = prefixes.into_iter().map(str::to_owned).collect();
            let result = adapter.register(layout, Arc::default(), None, 32, None);
            assert!(result.is_err());
        }
    }

    #[tokio::test]
    async fn subscriber_drains_live_store_events() {
        let ctx = Arc::new(zmq::Context::new());
        let publisher = ctx.socket(zmq::XPUB).unwrap();
        publisher.set_linger(0).unwrap();
        publisher.set_xpub_verbose(true).unwrap();
        publisher.bind("tcp://127.0.0.1:*").unwrap();
        let endpoint = publisher.get_last_endpoint().unwrap().unwrap();
        let index = Arc::new(KvBlockIndexer::new());
        let mut layout = access(16);
        layout.groups[0].object_prefixes.truncate(1);
        let adapter = MooncakeKvEventAdapter::start(&endpoint, ctx.clone()).unwrap();
        let pool = adapter
            .register(layout, index.clone(), None, 32, None)
            .unwrap();
        let binding = crate::kv_index::source::test_support::full_binding(
            RoutableTarget {
                instance_id: "worker".into(),
                dp_rank: 0,
            },
            16,
        )
        .with_shared_index(index)
        .with_pool_access(pool);
        let binding = Arc::new(binding);
        const PROMPT: [u32; 17] = [7; 17];
        let hash = binding.keys.generate_block_keys(&PROMPT)[0];
        let key = format!(
            "a@{}",
            hash.iter().map(|b| format!("{b:02x}")).collect::<String>()
        );
        let event = |event_type, object_key| {
            serde_json::json!({
                "event_type": event_type, "backend_id": "test", "tenant_id": "tenant",
                "object_key": object_key, "medium": "cpu",
            })
        };
        let send_payload = |publisher: &zmq::Socket, seq: u64, payload: &[u8]| {
            publisher
                .send_multipart([&b""[..], &seq.to_be_bytes(), payload], 0)
                .unwrap();
        };
        let encode = |events: Vec<serde_json::Value>| {
            rmp_serde::to_vec_named(&(0.0, events, None::<u32>)).unwrap()
        };
        let send = |publisher: &zmq::Socket, seq: u64, events: Vec<serde_json::Value>| {
            send_payload(publisher, seq, &encode(events));
        };
        let timeout = Duration::from_secs(3);
        let wait_for_subscription = async |publisher: &zmq::Socket, phase| {
            tokio::time::timeout(timeout, async {
                loop {
                    match publisher.recv_bytes(zmq::DONTWAIT) {
                        Ok(message) if message == [1] => break,
                        Ok(_) => {}
                        Err(zmq::Error::EAGAIN) => {
                            tokio::time::sleep(Duration::from_millis(5)).await
                        }
                        Err(error) => panic!("{error}"),
                    }
                }
            })
            .await
            .unwrap_or_else(|error| panic!("{phase}: subscriber did not subscribe: {error}"));
        };
        wait_for_subscription(&publisher, "initial subscription").await;

        let wait_for_hit = async |expected| {
            tokio::time::timeout(timeout, async {
                loop {
                    let mut cache = RequestHashCache::default();
                    cache.allow_pool = true;
                    let (matches, _) = binding.pool_matches(&PROMPT, 16, None, &mut cache);
                    let has_hit = !matches.hits.is_empty();
                    if has_hit == expected {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .expect("Store events did not update prefix coverage");
        };
        send(&publisher, 1, vec![event("stored", Some(&key))]);
        wait_for_hit(true).await;
        let other_key = format!("a@{}", "01".repeat(32));
        let unknown = serde_json::json!({"event_type": "future"});
        let noncanonical_key = format!("a@{}", key[2..].to_ascii_uppercase());
        send(
            &publisher,
            2,
            vec![
                unknown,
                event("removed", Some(&noncanonical_key)),
                event("stored", Some(&other_key)),
            ],
        );
        tokio::time::timeout(timeout, async {
            while adapter.state.lock().sources[0].chunks.len() != 2 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("an unknown event and a noncanonical removal must preserve coverage");
        wait_for_hit(true).await;
        send(&publisher, 3, vec![event("removed", Some(&other_key))]);
        send(&publisher, 4, vec![event("removed", Some(&key))]);
        wait_for_hit(false).await;
        send(&publisher, 5, vec![event("stored", Some(&key))]);
        wait_for_hit(true).await;
        // A forward gap withdraws the old prefix but admits the new batch.
        send(&publisher, 7, vec![event("stored", Some(&other_key))]);
        wait_for_hit(false).await;
        assert_eq!(adapter.state.lock().sources[0].chunks.len(), 1);
        send(&publisher, 8, vec![event("stored", Some(&key))]);
        wait_for_hit(true).await;

        send(
            &publisher,
            9,
            vec![serde_json::json!({"event_type": "stored"})],
        );
        wait_for_hit(false).await;
        send(&publisher, 10, vec![event("stored", Some(&key))]);
        wait_for_hit(true).await;

        let mut trailing = encode(vec![event("stored", Some(&key))]);
        trailing.push(0xc1);
        send_payload(&publisher, 11, &trailing);
        wait_for_hit(false).await;
        send(&publisher, 12, vec![event("stored", Some(&key))]);
        wait_for_hit(true).await;
        send(&publisher, 13, vec![event("cleared", None)]);
        wait_for_hit(false).await;
        assert_eq!(publisher.recv_bytes(zmq::DONTWAIT), Err(zmq::Error::EAGAIN));

        send(&publisher, 14, vec![event("stored", Some(&key))]);
        wait_for_hit(true).await;
        send(&publisher, 14, vec![event("stored", Some(&other_key))]);
        wait_for_hit(false).await;
        wait_for_subscription(&publisher, "sequence regression").await;
        send(&publisher, 20, vec![event("stored", Some(&key))]);
        wait_for_hit(true).await;

        // On a publisher restart the first sequence can equal the old cursor.
        drop(publisher);
        wait_for_hit(false).await;
        let publisher = ctx.socket(zmq::XPUB).unwrap();
        publisher.set_linger(0).unwrap();
        publisher.set_xpub_verbose(true).unwrap();
        publisher.bind(&endpoint).unwrap();
        wait_for_subscription(&publisher, "publisher restart").await;
        send(&publisher, 21, vec![event("stored", Some(&key))]);
        wait_for_hit(true).await;

        let sent_at = tokio::time::Instant::now();
        publisher
            .send_multipart([&b"worker-topic"[..], &22_u64.to_be_bytes(), &[]], 0)
            .unwrap();
        wait_for_hit(false).await;
        wait_for_subscription(&publisher, "unexpected worker topic").await;
        assert!(sent_at.elapsed() >= POLL, "reconnected without backoff");
        send(&publisher, 22, vec![event("stored", Some(&key))]);
        wait_for_hit(true).await;
    }

    #[tokio::test]
    async fn mooncake_subscriber_enables_ipv6_for_a_literal_endpoint() {
        let context = zmq::Context::new();
        let (socket, _monitor) =
            ConnectionMonitor::fresh_sub(&context, "tcp://[::1]:5557", "", Some(STORE_RECEIVE_HWM))
                .unwrap();
        assert!(socket.socket().is_ipv6().unwrap());
    }

    #[test]
    fn mooncake_batch_gauges_follow_only_accepted_batches() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let handle = recorder.handle();
        let adapter = Arc::new(MooncakeKvEventAdapter::default());
        let ctx = zmq::Context::new();
        let sender = ctx.socket(zmq::PAIR).unwrap();
        let receiver = ctx.socket(zmq::PAIR).unwrap();
        sender.bind("inproc://mooncake-batch-metrics").unwrap();
        receiver.connect("inproc://mooncake-batch-metrics").unwrap();
        let socket = ReadableSocket::Poll(receiver);
        let mut expected = None;
        let mut send = |seq: u64, payload: &[u8]| {
            sender
                .send_multipart([&b""[..], &seq.to_be_bytes(), payload], 0)
                .unwrap();
            assert_eq!(socket.socket().poll(zmq::POLLIN, 1000).unwrap(), 1);
            MooncakeKvEventAdapter::drain_live(&Arc::downgrade(&adapter), &socket, &mut expected)
        };
        let batch = |timestamp_ms: i64| {
            let clear = serde_json::json!({
                "event_type": "cleared", "backend_id": "test", "tenant_id": "tenant"
            });
            rmp_serde::to_vec_named(&(timestamp_ms, [clear], 0_u32)).unwrap()
        };
        let check = |seq: u64, seconds: f64| {
            let scrape = handle.render();
            assert!(scrape
                .lines()
                .any(|line| line == format!("vllm_router_mooncake_last_batch_sequence {seq}")));
            assert!(scrape.lines().any(|line| line
                == format!("vllm_router_mooncake_last_batch_timestamp_seconds {seconds}")));
        };

        assert!(send(4, &batch(1_730_000_000_125)));
        check(4, 1_730_000_000.125);
        let mut invalid = batch(1_730_000_001_000);
        invalid.push(0xc1);
        assert!(send(5, &invalid));
        check(4, 1_730_000_000.125);
        assert!(send(6, &batch(-1)));
        check(4, 1_730_000_000.125);
        // A gap clears coverage but still admits the new batch.
        assert!(send(8, &batch(1_730_000_002_500)));
        check(8, 1_730_000_002.5);
        assert!(!send(7, &batch(1_730_000_003_000)));
        check(8, 1_730_000_002.5);
    }

    #[test]
    fn mooncake_batch_gauge_writes_do_not_interleave() {
        use metrics::{
            Counter, Gauge, GaugeFn, Histogram, Key, KeyName, Metadata, Recorder, SharedString,
            Unit,
        };

        // Capture each set in order and give the other writer a chance to run.
        #[derive(Default)]
        struct Writes(Mutex<Vec<f64>>);
        impl GaugeFn for Writes {
            fn increment(&self, _: f64) {
                unreachable!()
            }
            fn decrement(&self, _: f64) {
                unreachable!()
            }
            fn set(&self, value: f64) {
                self.0.lock().push(value);
                std::thread::yield_now();
            }
        }

        #[derive(Default)]
        struct BatchRecorder {
            writes: Arc<Writes>,
        }
        impl Recorder for BatchRecorder {
            fn describe_counter(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
            fn describe_gauge(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
            fn describe_histogram(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
            fn register_counter(&self, _: &Key, _: &Metadata<'_>) -> Counter {
                Counter::noop()
            }
            fn register_histogram(&self, _: &Key, _: &Metadata<'_>) -> Histogram {
                Histogram::noop()
            }
            fn register_gauge(&self, _: &Key, _: &Metadata<'_>) -> Gauge {
                Gauge::from_arc(self.writes.clone())
            }
        }

        const BATCHES: usize = 128;
        let recorder = BatchRecorder::default();
        let start = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            for (ms, seq) in [(40_125, 40), (41_500, 41)] {
                let (recorder, start) = (&recorder, &start);
                scope.spawn(move || {
                    let _guard = metrics::set_default_local_recorder(recorder);
                    start.wait();
                    for _ in 0..BATCHES {
                        record_batch(ms, seq);
                    }
                });
            }
        });
        let writes = recorder.writes.0.lock();
        assert_eq!(writes.len(), 2 * BATCHES * 2);
        for pair in writes.chunks_exact(2) {
            assert!(pair == [40.125, 40.0] || pair == [41.5, 41.0], "{pair:?}");
        }
    }

    #[test]
    fn mooncake_coverage_metrics_sum_across_adapters() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            let layout = access(16);
            let first = Arc::new(MooncakeKvEventAdapter::default());
            let second = Arc::new(MooncakeKvEventAdapter::default());
            for adapter in [&first, &second] {
                adapter
                    .register(
                        layout.clone(),
                        Arc::new(KvBlockIndexer::new()),
                        None,
                        1,
                        None,
                    )
                    .unwrap();
            }
            let visible = |count| {
                assert!(handle.render().lines().any(|line| line
                    == format!("vllm_router_mooncake_pools{{state=\"visible\"}} {count}")));
            };
            visible(0);
            for adapter in [&first, &second] {
                adapter.apply(1, [event(Stored, "a", [7; 32], "cpu")]);
                adapter.maintain();
            }
            visible(2);
            drop(first);
            visible(1);
            drop(second);
            visible(0);
        });
    }

    #[test]
    fn late_pool_registration_uses_only_future_stores_on_the_current_stream() {
        let mut layout = access(16);
        layout.groups[0].object_prefixes.truncate(1);
        let adapter = Arc::new(MooncakeKvEventAdapter::default());
        let index = Arc::new(KvBlockIndexer::new());
        let binding = crate::kv_index::source::test_support::full_binding(
            RoutableTarget {
                instance_id: "worker".into(),
                dp_rank: 0,
            },
            16,
        )
        .with_shared_index(index.clone());
        const PROMPT: [u32; 17] = [7; 17];
        let hash = binding.keys.generate_block_keys(&PROMPT)[0];
        let clear = || event(Cleared, "", [0; 32], "");
        let store = || event(Stored, "a", hash, "cpu");

        adapter.apply(1, [store()]);
        let pool = adapter.register(layout, index, None, 32, None).unwrap();
        let binding = Arc::new(binding.with_pool_access(pool));
        let query = || {
            let mut cache = RequestHashCache::default();
            cache.allow_pool = true;
            binding.pool_matches(&PROMPT, 16, None, &mut cache).0.hits
        };
        assert!(
            query().is_empty(),
            "unobserved objects must not receive credit"
        );
        adapter.apply(2, vec![store()]);
        assert_eq!(query()[0].segments, [(0, 1)]);

        adapter.invalidate();
        assert!(query().is_empty());
        adapter.apply(3, [store()]);
        assert_eq!(query()[0].segments, [(0, 1)]);
        adapter.apply(
            4,
            [StoreEvent::Cleared(EventFields {
                backend_id: "test".into(),
                tenant_id: "another-tenant".into(),
                object_key: None,
                medium: None,
            })],
        );
        assert_eq!(query()[0].segments, [(0, 1)]);
        adapter.apply(5, [clear()]);
        assert!(query().is_empty());
        adapter.apply(6, [store(), clear(), store()]);
        assert_eq!(query()[0].segments, [(0, 1)]);
    }

    #[test]
    #[cfg(debug_assertions)]
    fn acceptance_idle_ttl_override_is_bounded_and_default_is_unchanged() {
        assert_eq!(test_idle_ttl(None).unwrap(), Duration::from_secs(60));
        assert_eq!(test_idle_ttl(Some("5")).unwrap(), Duration::from_secs(5));
        for invalid in ["", "0", "61", "-1", "5ms"] {
            assert!(test_idle_ttl(Some(invalid)).is_err());
        }
    }

    #[test]
    fn configured_idle_ttl_controls_retirement_boundary() {
        let index = Arc::new(KvBlockIndexer::new());
        let adapter = Arc::new(MooncakeKvEventAdapter {
            state: Mutex::new(AdapterState {
                idle_ttl: Duration::from_secs(5),
                ..AdapterState::default()
            }),
        });
        let pool = adapter
            .register(access(16), index.clone(), None, 32, None)
            .unwrap();
        adapter.apply(1, [event(Stored, "a", [7; 32], "cpu")]);
        let target = pool.owner.target();
        drop(pool);
        let now = tokio::time::Instant::now();
        let mut state = adapter.state.lock();
        state.expire_idle(now);
        state.expire_idle(now + Duration::from_secs(4));
        assert!(index.with_source_snapshot(&target, |_| ()).is_some());
        state.expire_idle(now + Duration::from_secs(5));
        assert!(index.with_source_snapshot(&target, |_| ()).is_none());
    }

    #[test]
    fn idle_pool_retirement_fences_only_the_expired_projection() {
        let index = Arc::new(KvBlockIndexer::new());
        let layout = access(16);
        let adapter = Arc::new(MooncakeKvEventAdapter::default());
        let idle = adapter
            .register(layout.clone(), index.clone(), None, 32, None)
            .unwrap();
        let active = adapter
            .register(
                layout.clone(),
                index.clone(),
                Some("adapter".into()),
                32,
                None,
            )
            .unwrap();
        let store = || event(Stored, "a", [7; 32], "cpu");
        adapter.apply(1, [store()]);
        let target = idle.owner.target();
        let version = index
            .with_source_snapshot(&target, |snapshot| snapshot.source_version())
            .unwrap();
        drop(idle);

        let now = tokio::time::Instant::now();
        let mut state = adapter.state.lock();
        state.expire_idle(now);
        state.expire_idle(now + PROJECTION_IDLE_TTL);
        assert!(!version.is_current());
        assert!(index.with_source_snapshot(&target, |_| ()).is_none());
        assert!(index
            .with_source_snapshot(&active.owner.target(), |_| ())
            .is_some());
        drop(state);

        let mut conflicting = layout.clone();
        conflicting.data_master = "another:50051".into();
        assert!(adapter
            .register(conflicting, index.clone(), None, 32, None)
            .is_err());
        drop(active);
        let mut state = adapter.state.lock();
        state.expire_idle(now + PROJECTION_IDLE_TTL);
        state.expire_idle(now + 2 * PROJECTION_IDLE_TTL);
        assert!(state.sources.is_empty());
        drop(state);

        let readmitted = adapter.register(layout, index, None, 32, None).unwrap();
        assert_eq!(readmitted.control.generation(), 0);
        adapter.apply(2, [store()]);
        assert_ne!(readmitted.control.generation(), 0);
    }

    #[test]
    fn mooncake_capacity_preserves_coverage_and_removals_revoke_request_memo() {
        use crate::kv_index::source::binding::SourceLease;

        let index = Arc::new(KvBlockIndexer::new());
        let mut layout = access(16);
        layout.groups[0].object_prefixes.truncate(1);
        let adapter = Arc::new(MooncakeKvEventAdapter::default());
        let pool = adapter
            .register(layout, index.clone(), None, 1, None)
            .unwrap();
        let make_binding = |worker: &str| {
            crate::kv_index::source::test_support::full_binding(
                RoutableTarget {
                    instance_id: worker.into(),
                    dp_rank: 0,
                },
                16,
            )
            .with_shared_index(index.clone())
            .with_pool_access(pool.clone())
        };
        let lease = SourceLease::new(Arc::new(AtomicBool::new(true)));
        let first = Arc::new(make_binding("a").with_source_binding(lease.clone()));
        let second = Arc::new(make_binding("b"));
        let prompt = [7; 17];
        let other = [8; 17];
        let hash = first.keys.generate_block_keys(&prompt)[0];
        let other_hash = first.keys.generate_block_keys(&other)[0];
        adapter.apply(
            1,
            [
                event(Cleared, "", [0; 32], ""),
                event(Stored, "a", hash, "cpu"),
                event(Stored, "a", other_hash, "cpu"),
            ],
        );

        let mut cache = RequestHashCache::default();
        cache.allow_pool = true;
        let mut proofs = Vec::new();
        for rank in [&first, &second] {
            let (hit, proof) = rank.pool_matches(&prompt, 16, None, &mut cache);
            assert_eq!(hit.hits[0].segments, [(0, 1)]);
            assert_eq!(hit.hits[0].target, rank.target);
            assert_eq!(proof.len(), 1);
            proofs.extend(proof);
            assert!(rank
                .pool_matches(&other, 16, None, &mut cache)
                .0
                .hits
                .is_empty());
        }
        for tokens in [&prompt, &other] {
            let (_, pages) = cache.pool_pages(tokens, &second, None, &pool).unwrap();
            assert_eq!(pages.endpoints.len(), 1);
        }

        // The same pages need a different projection for speculative decoding.
        let mut speculative = make_binding("c");
        speculative.tail_drop_group = Some(0);
        let (miss, proof) = Arc::new(speculative).pool_matches(&prompt, 16, None, &mut cache);
        assert!(miss.hits.is_empty() && proof.is_empty());
        lease.fence_hash();
        assert!(proofs[0].is_revoked());
        assert!(!proofs[1].is_revoked());

        adapter.apply(
            2,
            [
                event(Removed, "a", hash, "cpu"),
                event(Stored, "a", other_hash, "cpu"),
            ],
        );
        assert!(cache.pool_pages(&prompt, &second, None, &pool).is_none());
        assert!(proofs[1].is_revoked());
        let mut fresh = RequestHashCache::default();
        fresh.allow_pool = true;
        assert_eq!(
            second.pool_matches(&other, 16, None, &mut fresh).0.hits[0].segments,
            [(0, 1)]
        );
    }

    #[test]
    fn mooncake_mixed_restore_emits_a_disk_tail_and_stops_at_a_gap() {
        let index = Arc::new(KvBlockIndexer::new());
        let mut layout = access(16);
        layout.groups[0].object_prefixes.truncate(1);
        let mut disk_only_layout = layout.clone();
        disk_only_layout.groups[0].object_prefixes = vec!["b@".into()];
        let adapter = Arc::new(MooncakeKvEventAdapter::default());
        let pool = adapter
            .register(layout, index.clone(), None, 32, None)
            .unwrap();
        let disk_only_pool = adapter
            .register(disk_only_layout, index.clone(), None, 32, None)
            .unwrap();
        let binding = crate::kv_index::source::test_support::full_binding(
            RoutableTarget {
                instance_id: "worker".into(),
                dp_rank: 0,
            },
            16,
        )
        .with_shared_index(index)
        .with_pool_access(pool)
        .with_pool_access(disk_only_pool);
        let binding = Arc::new(binding);
        let prompt = [7; 65];
        let keys = binding.keys.generate_block_keys(&prompt);
        adapter.apply(
            1,
            [
                event(Cleared, "", [0; 32], ""),
                event(Stored, "a", keys[0], "cpu"),
                event(Stored, "a", keys[1], "cpu"),
                event(Stored, "a", keys[2], "disk"),
                event(Stored, "a", keys[3], "disk"),
                event(Stored, "b", keys[2], "disk"),
                event(Stored, "b", keys[3], "disk"),
            ],
        );
        let query = || {
            let mut cache = RequestHashCache::default();
            cache.allow_pool = true;
            binding.pool_matches(&prompt, 16, None, &mut cache).0
        };
        let matches = query();
        assert_eq!(matches.hits.len(), 1);
        assert_eq!(matches.hits[0].tier, StorageTier::External);
        assert_eq!(matches.hits[0].segments, [(0, 2)]);
        let [continuation] = matches.store_disk_continuations.as_slice() else {
            panic!("expected one mixed restore");
        };
        assert_eq!((continuation.ram_end, continuation.disk_end), (2, 4));
        adapter.apply(2, [event(Removed, "a", keys[2], "disk")]);
        let matches = query();
        assert_eq!(matches.hits.len(), 1);
        assert_eq!(matches.hits[0].segments, [(0, 2)]);
        assert!(matches.store_disk_continuations.is_empty());

        adapter.apply(
            3,
            [
                event(Cleared, "", [0; 32], ""),
                event(Stored, "a", keys[0], "disk"),
                event(Stored, "a", keys[1], "cpu"),
                event(Stored, "a", keys[2], "cpu"),
                event(Stored, "a", keys[3], "cpu"),
            ],
        );
        let matches = query();
        assert_eq!(matches.hits[0].segments, [(1, 4)]);
        let [continuation] = matches.store_disk_continuations.as_slice() else {
            panic!("expected one mixed restore");
        };
        assert_eq!(continuation.after_device(0, 0.5, 0.25), (4, 1.75));
        assert_eq!(continuation.after_device(2, 0.5, 0.25), (2, 1.0));
        adapter.apply(4, [event(Removed, "a", keys[1], "cpu")]);
        let matches = query();
        assert!(matches.store_disk_continuations.is_empty());
        assert_eq!(matches.hits[0].segments, [(0, 1)]);
        assert_eq!(matches.hits[0].tier, StorageTier::Disk);
    }

    #[test]
    fn mooncake_and_local_full_attention_drop_the_same_speculative_block() {
        use crate::kv_index::discovery::plain_full_rank;
        use crate::kv_index::source::endpoints::EventSource;
        use crate::kv_index::source::test_support::warm_full;
        use crate::kv_index::{CacheCapabilities, TieredMatchProvider};

        let source = EventSource {
            source: "worker".into(),
            dp_rank: 0,
            pub_endpoint: "tcp://127.0.0.1:5557".into(),
            replay_endpoint: Some("tcp://127.0.0.1:5558".into()),
            topic: "boot".into(),
            hwm: None,
        };
        let mut rank = plain_full_rank(0, "model".into(), source.topic.clone(), 16);
        rank.hash_seed = Some("0".into());
        rank.speculative_tokens = 1;
        rank.tail_drop_groups = Some(vec![0]);
        let report = CacheCapabilities {
            schema_version: 1,
            ranks: vec![rank],
            adapters: Vec::new(),
            mooncake_pools: Vec::new(),
        };
        let binding = report.bind_worker_source(&source, "model", 32).unwrap();
        assert_eq!(binding.tail_drop_group, Some(0));
        let mut layout = access(16);
        layout.groups[0].object_prefixes.truncate(1);
        let adapter = Arc::new(MooncakeKvEventAdapter::default());
        let pool = adapter
            .register(layout, binding.index.clone(), None, 32, None)
            .unwrap();
        let binding = Arc::new(binding.with_pool_access(pool));
        let prompt = [7; 49];
        let keys = binding.keys.generate_block_keys(&prompt);
        adapter.apply(
            1,
            std::iter::once(event(Cleared, "", [0; 32], ""))
                .chain(keys.iter().map(|&hash| event(Stored, "a", hash, "cpu"))),
        );
        binding.begin_empty(0);
        warm_full(&binding, 0, &prompt[..48]);
        let local = binding.matches(&prompt, 16, None, 0);
        assert_eq!(local[0].segments, [(0, 2)]);
        let mut cache = RequestHashCache::default();
        cache.allow_pool = true;
        let store = binding.pool_matches(&prompt, 16, None, &mut cache).0;
        assert_eq!(store.hits[0].segments, local[0].segments);
    }

    #[test]
    fn coverage_waits_for_shards_and_chunks_and_revokes_ram_before_disk() {
        let index = Arc::new(KvBlockIndexer::new());
        let layout = access(16);
        let adapter = Arc::new(MooncakeKvEventAdapter::default());
        let source = adapter
            .register(layout, index.clone(), None, 32, None)
            .unwrap();
        let binding = SourceBinding::new(
            RoutableTarget {
                instance_id: "worker".into(),
                dp_rank: 0,
            },
            vec![CacheGroup {
                group_idx: 0,
                block_size: 32,
                kind: GroupRule::FullAttention,
            }],
            16,
            0,
            32,
        )
        .unwrap()
        .with_shared_index(index)
        .with_pool_access(source.clone());
        let binding = Arc::new(binding);
        const PROMPT: [u32; 33] = [7; 33];
        let keys = binding.keys.generate_block_keys(&PROMPT);
        let grant = WorkerLayoutGrant {
            active: Arc::new(AtomicBool::new(true)),
            expires_at: None,
        };
        let query = |cache: &mut RequestHashCache<'_>| {
            cache.allow_pool = true;
            cache.placement = Some(Vec::new());
            let pool = binding.pool_matches(&PROMPT, 32, None, cache);
            binding
                .append_pool_matches(Vec::new(), pool, grant.clone(), cache)
                .hits
        };

        // One disk shard is insufficient even when mixed media is enabled.
        // An observation before a clear cannot complete a later chunk.
        adapter.apply(0, keys.iter().map(|&hash| event(Stored, "a", hash, "disk")));
        assert!(query(&mut RequestHashCache::default()).is_empty());
        adapter.apply(1, vec![event(Cleared, "", [0; 32], "")]);
        adapter.apply(
            2,
            vec![
                event(Stored, "b", keys[0], "cpu"),
                event(Stored, "a", keys[1], "cpu"),
            ],
        );
        assert!(query(&mut RequestHashCache::default()).is_empty());
        adapter.apply(3, vec![event(Stored, "b", keys[1], "cpu")]);
        assert!(query(&mut RequestHashCache::default()).is_empty());
        adapter.apply(4, [event(Stored, "a", keys[0], "cpu")]);
        let mut cache = RequestHashCache::default();
        let hits = query(&mut cache);
        assert!(hits
            .iter()
            .any(|hit| hit.tier == StorageTier::External && hit.segments == [(0, 1)]));
        let proofs = cache.placement.take().unwrap();
        assert_eq!(proofs.len(), 1);
        assert!(proofs.iter().all(|proof| !proof.is_revoked()));
        assert!(proofs
            .iter()
            .all(|proof| proof.target() == &binding.target && proof.is_pool()));

        adapter.apply(
            5,
            vec![
                event(Stored, "b", keys[1], "disk"),
                event(Removed, "b", keys[1], "cpu"),
                event(Removed, "b", keys[1], "cpu"),
            ],
        );
        assert!(proofs.iter().all(|proof| proof.is_revoked()));
        let mut cache = RequestHashCache::default();
        let hits = query(&mut cache);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].tier, StorageTier::Disk);

        let proofs = cache.placement.take().unwrap();
        // A new medium leaves known replicas readable, while a removal with
        // an unknown medium must withdraw credit for the affected object.
        let future_store = event(Stored, "b", keys[1], "other");
        let keyless_store = StoreEvent::Stored(EventFields {
            backend_id: "test".into(),
            tenant_id: "tenant".into(),
            object_key: None,
            medium: Some("other".into()),
        });
        adapter.apply(6, [future_store, keyless_store]);
        assert!(proofs.iter().all(|proof| !proof.is_revoked()));
        assert_eq!(
            query(&mut RequestHashCache::default())[0].tier,
            StorageTier::Disk
        );
        adapter.apply(7, vec![event(Removed, "b", keys[1], "other")]);
        assert!(proofs.iter().all(|proof| proof.is_revoked()));
        assert!(query(&mut RequestHashCache::default()).is_empty());
        adapter.apply(8, vec![event(Stored, "b", keys[1], "cpu")]);
        let hits = query(&mut RequestHashCache::default());
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].tier, StorageTier::External);

        // A tail that merely touches the local prefix cannot establish a
        // Store prefix. Keep only the second physical block in the pool.
        const LONG_PROMPT: [u32; 65] = [7; 65];
        let long_keys = binding.keys.generate_block_keys(&LONG_PROMPT);
        adapter.apply(
            9,
            vec![
                event(Removed, "a", keys[0], "cpu"),
                event(Stored, "a", long_keys[2], "cpu"),
                event(Stored, "b", long_keys[2], "cpu"),
                event(Stored, "a", long_keys[3], "cpu"),
                event(Stored, "b", long_keys[3], "cpu"),
            ],
        );
        let mut cache = RequestHashCache::default();
        cache.allow_pool = true;
        assert!(binding
            .pool_matches(&LONG_PROMPT, 32, None, &mut cache)
            .0
            .hits
            .is_empty());

        adapter.invalidate();
        assert!(query(&mut RequestHashCache::default()).is_empty());
        assert_eq!(source.control.generation(), 0);
    }

    #[test]
    fn hybrid_store_match_requires_the_checkpoint_at_its_restore_boundary() {
        let index = Arc::new(KvBlockIndexer::new());
        let mut layout = access(16);
        layout.groups.push(PoolGroup {
            group_idx: 1,
            chunk_tokens: 16,
            object_prefixes: vec!["a@state@".into()],
        });
        let adapter = Arc::new(MooncakeKvEventAdapter::default());
        let source = adapter
            .register(layout, index.clone(), None, 32, None)
            .unwrap();
        let binding = SourceBinding::new(
            RoutableTarget {
                instance_id: "hybrid".into(),
                dp_rank: 0,
            },
            vec![
                CacheGroup {
                    group_idx: 0,
                    block_size: 16,
                    kind: GroupRule::FullAttention,
                },
                CacheGroup {
                    group_idx: 1,
                    block_size: 16,
                    kind: GroupRule::Checkpoint,
                },
            ],
            16,
            0,
            32,
        )
        .unwrap()
        .with_shared_index(index)
        .with_pool_access(source);
        let binding = Arc::new(binding);
        const PROMPT: [u32; 33] = [9; 33];
        let hashes = binding.keys.generate_block_keys(&PROMPT);
        let query = || {
            let mut cache = RequestHashCache::default();
            cache.allow_pool = true;
            binding.pool_matches(&PROMPT, 16, None, &mut cache).0.hits
        };
        adapter.apply(1, vec![event(Cleared, "", [0; 32], "")]);
        adapter.apply(
            2,
            hashes.iter().flat_map(|&hash| {
                [
                    event(Stored, "a", hash, "cpu"),
                    event(Stored, "b", hash, "cpu"),
                ]
            }),
        );
        assert!(query().is_empty());
        adapter.apply(3, vec![event(Stored, "a@state", hashes[1], "cpu")]);
        let hits = query();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].tier, StorageTier::External);
        assert_eq!(hits[0].segments, [(0, 2)]);
        adapter.apply(4, vec![event(Removed, "a@state", hashes[1], "cpu")]);
        assert!(query().is_empty());
    }

    #[test]
    fn fine_grained_store_restore_requires_contiguous_attention_and_exact_checkpoints() {
        let index = Arc::new(KvBlockIndexer::new());
        let mut layout = access(16);
        let mut groups = vec![CacheGroup {
            group_idx: 0,
            block_size: 64,
            kind: GroupRule::FullAttention,
        }];
        for (group_idx, prefix) in [(1, "state-a"), (2, "state-b")] {
            layout.groups.push(PoolGroup {
                group_idx,
                chunk_tokens: 64,
                object_prefixes: vec![format!("{prefix}@")],
            });
            groups.push(CacheGroup {
                group_idx,
                block_size: 64,
                kind: GroupRule::Checkpoint,
            });
        }
        let adapter = Arc::new(MooncakeKvEventAdapter::default());
        let source = adapter
            .register(layout, index.clone(), None, 32, None)
            .unwrap();
        let binding = SourceBinding::new(
            RoutableTarget {
                instance_id: "hybrid".into(),
                dp_rank: 0,
            },
            groups,
            16,
            0,
            32,
        )
        .unwrap()
        .with_shared_index(index)
        .with_pool_access(source);
        let mut binding = Arc::new(binding);

        const PROMPT: [u32; 113] = [9; 113];
        let hashes = binding.keys.generate_block_keys(&PROMPT);
        let mut stored = Vec::new();
        for &hash in &hashes {
            stored.push(event(Stored, "a", hash, "cpu"));
            stored.push(event(Stored, "b", hash, "cpu"));
        }
        for prefix in ["state-a", "state-b"] {
            stored.push(event(Stored, prefix, hashes[3], "cpu")); // h64
            stored.push(event(Stored, prefix, hashes[6], "cpu")); // h112
        }
        adapter.apply(1, vec![event(Cleared, "", [0; 32], "")]);
        adapter.apply(2, stored);

        let assert_boundary = |binding: &Arc<SourceBinding>, tokens: u32| {
            let mut cache = RequestHashCache::default();
            cache.allow_pool = true;
            let (matches, _) = binding.pool_matches(&PROMPT, 16, None, &mut cache);
            let hits = matches.hits;
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].tier, StorageTier::External);
            assert_eq!(hits[0].segments, [(0, tokens / 16)]);
        };
        assert_boundary(&binding, 64);
        Arc::get_mut(&mut binding).unwrap().partial_hash_hits = true;
        assert_boundary(&binding, 112);

        // h112 still exists, but it can't prove the missing h96 shard.
        adapter.apply(3, vec![event(Removed, "b", hashes[5], "cpu")]);
        assert_boundary(&binding, 64);
        adapter.apply(4, vec![event(Stored, "b", hashes[5], "cpu")]);
        assert_boundary(&binding, 112);

        adapter.apply(5, vec![event(Removed, "state-b", hashes[6], "cpu")]);
        assert_boundary(&binding, 64);

        // The same rank cannot restore an interior boundary using larger chunks.
        let mut layout = binding.pool_access.as_ref().unwrap().read()[0]
            .access
            .clone();
        layout.groups[0].chunk_tokens = 32;
        let larger = adapter
            .register(layout, binding.index.clone(), None, 32, None)
            .unwrap();
        *binding.pool_access.as_ref().unwrap().write() = vec![larger];
        adapter.apply(
            6,
            ["a", "b"]
                .into_iter()
                .flat_map(|prefix| [1, 3, 5].map(|i| event(Stored, prefix, hashes[i], "cpu")))
                .chain(
                    ["state-a", "state-b"]
                        .into_iter()
                        .flat_map(|prefix| [3, 5].map(|i| event(Stored, prefix, hashes[i], "cpu"))),
                ),
        );
        assert_boundary(&binding, 64);
    }
}
