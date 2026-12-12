//! Project Mooncake Master object events into the existing hash-page index.

mod placement;
pub(crate) use placement::StoreDiskContinuation;

use parking_lot::Mutex;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::{Arc, Weak};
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
}

// Each vector entry represents one required object and its readable media.
type ChunkCoverage = HashMap<(u32, SequenceHash), Vec<u8>>;

const RAM: u8 = 1;
const DISK: u8 = 2;
const POLL: Duration = Duration::from_secs(1);
const STORE_RECEIVE_HWM: i32 = 16_384;
const CLEAR_WARN_INTERVAL: Duration = Duration::from_secs(60);
const PROJECTION_IDLE_TTL: Duration = Duration::from_secs(60);

struct StoreEvent {
    event_type: EventType,
    fields: EventFields,
}

#[derive(Clone, Copy)]
enum EventType {
    Stored,
    Removed,
    Cleared,
}

#[derive(Deserialize)]
struct EventFields {
    backend_id: String,
    tenant_id: String,
    object_key: Option<String>,
    medium: Option<String>,
}

#[derive(Deserialize)]
#[serde(tag = "event_type", rename_all = "lowercase")]
enum WireEvent {
    Stored(EventFields),
    Removed(EventFields),
    Cleared(EventFields),
    #[serde(other)]
    Unknown,
}

impl WireEvent {
    fn into_event(self) -> Option<StoreEvent> {
        let (event_type, fields) = match self {
            Self::Stored(fields) => (EventType::Stored, fields),
            Self::Removed(fields) => (EventType::Removed, fields),
            Self::Cleared(fields) => (EventType::Cleared, fields),
            Self::Unknown => {
                record_event("unknown_type");
                tracing::debug!("ignoring an unknown Mooncake event type");
                return None;
            }
        };
        Some(StoreEvent { event_type, fields })
    }
}

fn decode_batch(payload: &[u8]) -> Result<Vec<WireEvent>, rmp_serde::decode::Error> {
    let mut decoder = rmp_serde::Deserializer::new(std::io::Cursor::new(payload));
    let (_, events, _): (serde::de::IgnoredAny, Vec<WireEvent>, serde::de::IgnoredAny) =
        Deserialize::deserialize(&mut decoder)?;
    if decoder.position() != payload.len() as u64 {
        return Err(rmp_serde::decode::Error::Syntax(
            "trailing bytes after Mooncake event batch".into(),
        ));
    }
    Ok(events)
}

fn record_event(result: &'static str) {
    metrics::counter!("vllm_router_mooncake_events_total", "result" => result).increment(1);
}

#[derive(Default)]
struct TenantState {
    data_master: Option<String>,
    cleared: bool,
    configured: bool,
    projections: usize,
}

struct PoolProjection {
    source: Arc<PoolSource>,
    chunks: ChunkCoverage,
    idle_since: Option<tokio::time::Instant>,
    _index_pin: Option<StoreIndexPin>,
}

#[derive(Default)]
struct AdapterState {
    sources: Vec<PoolProjection>,
    // Only configured or discovered backend/tenant pairs are tracked.
    tenants: HashMap<String, HashMap<String, TenantState>>,
    waiting_since: Option<tokio::time::Instant>,
    reported_coverage: [usize; 3],
}

impl AdapterState {
    fn expire_idle(&mut self, now: tokio::time::Instant) {
        let tenants = &mut self.tenants;
        self.sources.retain_mut(|projection| {
            let source = &projection.source;
            // The adapter has one reference; worker bindings retain the others.
            if Arc::strong_count(source) != 1 {
                projection.idle_since = None;
                return true;
            }
            let since = *projection.idle_since.get_or_insert(now);
            if now.duration_since(since) < PROJECTION_IDLE_TTL {
                return true;
            }
            source
                .index
                .retire_source(&source.owner.source, source.owner.dp_rank);
            let backend = tenants
                .get_mut(&source.access.backend_id)
                .expect("projection backend is registered");
            let tenant = backend
                .get_mut(&source.access.tenant_id)
                .expect("projection tenant is registered");
            tenant.projections -= 1;
            if tenant.projections == 0 && !tenant.configured {
                backend.remove(&source.access.tenant_id);
                if backend.is_empty() {
                    tenants.remove(&source.access.backend_id);
                }
            }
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
        let waiting = self.sources.len() - visible;
        if waiting == 0 {
            self.waiting_since = None;
        } else {
            self.waiting_since
                .get_or_insert_with(tokio::time::Instant::now);
        }
        let totals = [visible, waiting, chunks];
        let gauges = [
            metrics::gauge!("vllm_router_mooncake_pools", "state" => "visible"),
            metrics::gauge!("vllm_router_mooncake_pools", "state" => "waiting_clear"),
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

    fn warn_if_waiting(&mut self) {
        if let Some(since) = &mut self.waiting_since {
            if since.elapsed() >= CLEAR_WARN_INTERVAL {
                tracing::warn!("Mooncake Store credit is waiting for a matching tenant clear");
                *since = tokio::time::Instant::now();
            }
        }
    }
}

pub(crate) struct MooncakeKvEventAdapter {
    state: Mutex<AdapterState>,
}

impl MooncakeKvEventAdapter {
    fn new<'a>(configured_pools: impl IntoIterator<Item = &'a PoolAccess>) -> Self {
        let mut state = AdapterState::default();
        for access in configured_pools {
            state
                .tenants
                .entry(access.backend_id.clone())
                .or_default()
                .entry(access.tenant_id.clone())
                .or_default()
                .configured = true;
        }
        Self {
            state: Mutex::new(state),
        }
    }

    pub(crate) fn start<'a>(
        endpoint: &str,
        context: Arc<zmq::Context>,
        configured_pools: impl IntoIterator<Item = &'a PoolAccess>,
    ) -> Result<Arc<Self>, String> {
        let first = ConnectionMonitor::fresh_sub(&context, endpoint, "", Some(STORE_RECEIVE_HWM))
            .map_err(|error| error.to_string())?;
        let adapter = Arc::new(Self::new(configured_pools));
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
        let tenant = state
            .tenants
            .get(&access.backend_id)
            .and_then(|backend| backend.get(&access.tenant_id));
        if tenant
            .and_then(|tenant| tenant.data_master.as_ref())
            .is_some_and(|master| *master != access.data_master)
        {
            return Err("one Mooncake backend/tenant maps to multiple data Masters".into());
        }
        let live = tenant.is_some_and(|tenant| tenant.cleared);
        for projection in &mut state.sources {
            let source = &projection.source;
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
        let tenant = state
            .tenants
            .entry(access.backend_id.clone())
            .or_default()
            .entry(access.tenant_id.clone())
            .or_default();
        tenant
            .data_master
            .get_or_insert_with(|| access.data_master.clone());
        tenant.projections += 1;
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
        });
        tracing::debug!(slot, "registered Mooncake pool source");
        if live {
            // Retain the barrier, but start with no coverage for past objects.
            source.reset(true);
        }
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
        state.warn_if_waiting();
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
                        tokio::time::sleep(POLL).await;
                        continue;
                    }
                },
            };
            // The wire cursor covers every batch on this connection, across all tenants.
            let mut expected = None;
            loop {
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
                if ready.is_err()
                    || !matches!(monitor.drain(), Ok((false, _)))
                    || !Self::drain_live(&adapter, &socket, &mut expected)
                {
                    break;
                }
                // Bound the work per wakeup and let another subscriber or request run.
                tokio::task::yield_now().await;
            }
            let Some(adapter) = adapter.upgrade() else {
                return;
            };
            record_event("stream_reset");
            adapter.invalidate();
            drop(adapter);
            // Recreate the socket so frames queued before disconnect cannot supply a baseline.
            tokio::time::sleep(POLL).await;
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
                tracing::warn!("Mooncake event sequence gap; waiting for a tenant clear");
            }
            *expected = Some(seq + 1);
            let events = match decode_batch(payload) {
                Ok(events) => events,
                Err(error) => {
                    record_event("invalid_batch");
                    if !gap {
                        adapter.invalidate();
                    }
                    tracing::warn!(%error, "invalid Mooncake event batch; waiting for a tenant clear");
                    continue;
                }
            };
            adapter.apply(seq, events.into_iter().filter_map(WireEvent::into_event));
        }
        true
    }

    fn invalidate(&self) {
        let mut state = self.state.lock();
        for tenant in state.tenants.values_mut().flat_map(HashMap::values_mut) {
            tenant.cleared = false;
        }
        for projection in &mut state.sources {
            if projection.source.control.generation() != 0 {
                projection.source.reset(false);
                projection.chunks = HashMap::new();
            }
        }
    }

    fn apply(&self, seq: u64, events: impl IntoIterator<Item = StoreEvent>) {
        let events = events
            .into_iter()
            .filter_map(|event| {
                let medium = match (event.event_type, event.fields.medium.as_deref()) {
                    (EventType::Cleared, _) => 0,
                    (_, Some("cpu")) => RAM,
                    (_, Some("disk")) => DISK,
                    (kind, medium) => {
                        static WARN_UNKNOWN: std::sync::Once = std::sync::Once::new();
                        record_event("unknown_medium");
                        WARN_UNKNOWN.call_once(|| {
                            tracing::warn!(?medium, "Mooncake Store reported an unknown medium");
                        });
                        if matches!(kind, EventType::Stored) {
                            return None;
                        }
                        RAM | DISK
                    }
                };
                Some((event, medium))
            })
            .collect::<Vec<_>>();
        if events.is_empty() {
            return;
        }
        let mut state = self.state.lock();
        for (event, _) in events
            .iter()
            .filter(|(event, _)| matches!(event.event_type, EventType::Cleared))
        {
            if let Some(tenant) = state
                .tenants
                .get_mut(&event.fields.backend_id)
                .and_then(|tenants| tenants.get_mut(&event.fields.tenant_id))
            {
                tenant.cleared = true;
            }
        }
        for PoolProjection { source, chunks, .. } in &mut state.sources {
            let mut events = events
                .iter()
                .filter(|(event, _)| {
                    event.fields.backend_id == source.access.backend_id
                        && event.fields.tenant_id == source.access.tenant_id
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
                    for (event, medium) in events {
                        if matches!(event.event_type, EventType::Cleared) {
                            batch.clear_owner_exact(&source.owner);
                            chunks.clear();
                            tracing::debug!(
                                slot = target.dp_rank,
                                seq,
                                "Mooncake pool received tenant clear"
                            );
                            state.reset(None, true);
                        } else if state.visible() {
                            match source.apply_object(chunks, batch, event, *medium) {
                                Ok(removed) => withdrawn |= removed,
                                Err(()) => {
                                    record_event("invalid_object_event");
                                    tracing::warn!(
                                        "invalid Mooncake object event, waiting for a tenant clear"
                                    );
                                    chunks.clear();
                                    batch.clear_owner_exact(&source.owner);
                                    state.reset(None, false);
                                }
                            }
                        }
                    }
                    if withdrawn && state.visible() {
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
    fn reset(&self, visible: bool) {
        self.index.with_stream_batch(
            &self.owner.target(),
            &self.owner,
            &self.control,
            |state, batch| {
                batch.clear_owner_exact(&self.owner);
                state.reset(None, visible);
            },
        );
    }

    fn apply_object(
        &self,
        chunks: &mut ChunkCoverage,
        batch: &mut IndexBatch<'_>,
        event: &StoreEvent,
        medium: u8,
    ) -> Result<bool, ()> {
        let stored = matches!(event.event_type, EventType::Stored);
        let key = event.fields.object_key.as_deref().ok_or(())?;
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
                record_event("capacity");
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
                (true, false) => batch
                    .remove_hash_pages(&self.owner, group.group_idx, tier, &[hash], false)
                    .map_err(|_| ())?,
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
                        record_event("capacity");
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

    fn access(chunk_tokens: u32) -> PoolAccess {
        let mut pool = full_attention_pool("pool:50051", "tenant", 0, chunk_tokens);
        pool.backend_id = "test".into();
        pool.allow_mixed_media = true;
        pool.groups[0].object_prefixes = vec!["a@".into(), "b@".into()];
        pool
    }

    fn event(kind: EventType, prefix: &str, hash: SequenceHash, medium: &str) -> StoreEvent {
        let hex: String = hash.iter().map(|b| format!("{b:02x}")).collect();
        StoreEvent {
            event_type: kind,
            fields: EventFields {
                backend_id: "test".into(),
                tenant_id: "tenant".into(),
                object_key: Some(format!("{prefix}@{hex}")),
                medium: Some(medium.into()),
            },
        }
    }

    #[tokio::test]
    async fn subscriber_drains_live_store_events() {
        let ctx = Arc::new(zmq::Context::new());
        let publisher = ctx.socket(zmq::XPUB).unwrap();
        publisher.set_linger(0).unwrap();
        publisher.bind("tcp://127.0.0.1:*").unwrap();
        let endpoint = publisher.get_last_endpoint().unwrap().unwrap();
        let index = Arc::new(KvBlockIndexer::new());
        let mut layout = access(16);
        layout.groups[0].object_prefixes.truncate(1);
        let adapter = MooncakeKvEventAdapter::start(&endpoint, ctx.clone(), [&layout]).unwrap();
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
        let send_payload = |seq: u64, payload: &[u8]| {
            publisher
                .send_multipart([&b""[..], &seq.to_be_bytes(), payload], 0)
                .unwrap();
        };
        let encode = |events: Vec<serde_json::Value>| {
            rmp_serde::to_vec_named(&(0.0, events, None::<u32>)).unwrap()
        };
        let send = |seq: u64, events: Vec<serde_json::Value>| {
            send_payload(seq, &encode(events));
        };
        let timeout = Duration::from_secs(3);
        tokio::time::timeout(timeout, async {
            loop {
                match publisher.recv_bytes(zmq::DONTWAIT) {
                    Ok(message) => {
                        assert_eq!(message, [1]);
                        break;
                    }
                    Err(zmq::Error::EAGAIN) => tokio::time::sleep(Duration::from_millis(5)).await,
                    Err(error) => panic!("{error}"),
                }
            }
        })
        .await
        .expect("subscriber did not subscribe");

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
        send(1, vec![event("cleared", None), event("stored", Some(&key))]);
        wait_for_hit(true).await;
        let unknown = serde_json::json!({"event_type": "future"});
        let noncanonical_key = format!("a@{}", key[2..].to_ascii_uppercase());
        send(2, vec![unknown, event("removed", Some(&noncanonical_key))]);
        send(3, vec![event("removed", Some(&key))]);
        wait_for_hit(false).await;
        send(4, vec![event("stored", Some(&key))]);
        wait_for_hit(true).await;
        send(6, vec![event("stored", Some(&key))]);
        wait_for_hit(false).await;
        send(7, vec![event("cleared", None), event("stored", Some(&key))]);
        wait_for_hit(true).await;

        send_payload(8, &[0xc1]);
        wait_for_hit(false).await;
        send(9, vec![event("stored", Some(&key))]);
        send(
            10,
            vec![event("cleared", None), event("stored", Some(&key))],
        );
        wait_for_hit(true).await;

        let clear_and_store = || vec![event("cleared", None), event("stored", Some(&key))];
        let mut trailing = encode(clear_and_store());
        trailing.push(0xc1);
        send_payload(11, &trailing);
        wait_for_hit(false).await;
        send(12, clear_and_store());
        wait_for_hit(true).await;
        assert_eq!(publisher.recv_bytes(zmq::DONTWAIT), Err(zmq::Error::EAGAIN));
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
    fn mooncake_coverage_metrics_sum_across_adapters() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            let layout = access(16);
            let first = Arc::new(MooncakeKvEventAdapter::new([&layout]));
            let second = Arc::new(MooncakeKvEventAdapter::new([&layout]));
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
            let waiting = |count| {
                assert!(handle.render().lines().any(|line| line
                    == format!("vllm_router_mooncake_pools{{state=\"waiting_clear\"}} {count}")));
            };
            waiting(2);
            first.apply(1, [event(EventType::Cleared, "", [0; 32], "")]);
            waiting(2);
            first.state.lock().report_coverage();
            waiting(1);
            drop(first);
            waiting(1);
            drop(second);
            waiting(0);
        });
    }

    #[test]
    fn late_pool_registration_uses_only_future_stores_on_the_current_stream() {
        use EventType::{Cleared, Stored};

        let mut layout = access(16);
        layout.groups[0].object_prefixes.truncate(1);
        let adapter = Arc::new(MooncakeKvEventAdapter::new([&layout]));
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

        adapter.apply(1, vec![clear(), store()]);
        let pool = adapter
            .register(layout.clone(), index, None, 32, None)
            .unwrap();
        let binding = binding.with_pool_access(pool);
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
        let new_pool = adapter
            .register(layout, Arc::new(KvBlockIndexer::new()), None, 32, None)
            .unwrap();
        let mut unrelated_clear = clear();
        unrelated_clear.fields.tenant_id = "another-tenant".into();
        adapter.apply(3, vec![unrelated_clear, store()]);
        assert_eq!(new_pool.control.generation(), 0);
        adapter.apply(4, vec![clear(), store()]);
        assert_ne!(new_pool.control.generation(), 0);
    }

    #[test]
    fn idle_pool_retirement_fences_only_the_expired_projection() {
        let index = Arc::new(KvBlockIndexer::new());
        let layout = access(16);
        let adapter = Arc::new(MooncakeKvEventAdapter::new([&layout]));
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
        adapter.apply(1, [event(EventType::Cleared, "", [0; 32], "")]);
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

        let mut conflicting = layout;
        conflicting.data_master = "another:50051".into();
        drop(active);
        let mut state = adapter.state.lock();
        state.expire_idle(now + PROJECTION_IDLE_TTL);
        state.expire_idle(now + 2 * PROJECTION_IDLE_TTL);
        assert!(state.sources.is_empty());
        drop(state);
        assert!(adapter
            .register(conflicting, index, None, 32, None)
            .is_err());
    }

    #[test]
    fn expired_discovered_tenant_requires_a_fresh_clear() {
        use EventType::{Cleared, Stored};

        let configured = access(16);
        let mut discovered = access(16);
        discovered.backend_id = "discovered".into();
        discovered.groups[0].object_prefixes.truncate(1);
        let adapter = Arc::new(MooncakeKvEventAdapter::new([&configured]));
        let index = Arc::new(KvBlockIndexer::new());
        let register = |layout: &PoolAccess, namespace| {
            adapter
                .register(layout.clone(), index.clone(), namespace, 32, None)
                .unwrap()
        };
        let expire_idle = || {
            let now = tokio::time::Instant::now();
            let mut state = adapter.state.lock();
            state.expire_idle(now);
            state.expire_idle(now + PROJECTION_IDLE_TTL);
        };
        let discovered_event = |kind| {
            let mut row = event(kind, "a", [7; 32], "cpu");
            row.fields.backend_id.clone_from(&discovered.backend_id);
            row
        };

        let idle = register(&discovered, None);
        let active = register(&discovered, Some("adapter".into()));
        adapter.apply(
            1,
            [event(Cleared, "", [0; 32], ""), discovered_event(Cleared)],
        );
        drop(idle);
        expire_idle();
        assert!(
            adapter.state.lock().tenants[&discovered.backend_id][&discovered.tenant_id].cleared
        );
        assert_ne!(active.control.generation(), 0);

        drop(active);
        expire_idle();
        assert!(!adapter
            .state
            .lock()
            .tenants
            .contains_key(&discovered.backend_id));
        adapter.apply(2, [discovered_event(Cleared)]);
        let readmitted = register(&discovered, None);
        adapter.apply(3, [discovered_event(Stored)]);
        assert_eq!(readmitted.control.generation(), 0);
        assert_ne!(register(&configured, None).control.generation(), 0);

        adapter.apply(4, [discovered_event(Cleared), discovered_event(Stored)]);
        assert_ne!(readmitted.control.generation(), 0);
        assert_eq!(adapter.state.lock().sources[0].chunks.len(), 1);
    }

    #[test]
    fn mooncake_capacity_preserves_coverage_and_removals_revoke_request_memo() {
        let index = Arc::new(KvBlockIndexer::new());
        let mut layout = access(16);
        layout.groups[0].object_prefixes.truncate(1);
        let adapter = Arc::new(MooncakeKvEventAdapter::new([&layout]));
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
        let first = make_binding("a");
        let second = make_binding("b");
        let prompt = [7; 17];
        let other = [8; 17];
        let hash = first.keys.generate_block_keys(&prompt)[0];
        let other_hash = first.keys.generate_block_keys(&other)[0];
        adapter.apply(
            1,
            [
                event(EventType::Cleared, "", [0; 32], ""),
                event(EventType::Stored, "a", hash, "cpu"),
                event(EventType::Stored, "a", other_hash, "cpu"),
            ],
        );

        let mut cache = RequestHashCache::default();
        cache.allow_pool = true;
        let first_pages = cache.pool_pages(&prompt, &first, None, &pool).unwrap().1 as *const _;
        let second_pages = cache.pool_pages(&prompt, &second, None, &pool).unwrap().1 as *const _;
        assert_eq!(first_pages, second_pages);
        assert_eq!(
            second.pool_matches(&prompt, 16, None, &mut cache).0.hits[0].segments,
            [(0, 1)]
        );
        assert!(second
            .pool_matches(&other, 16, None, &mut cache)
            .0
            .hits
            .is_empty());

        adapter.apply(
            2,
            [
                event(EventType::Removed, "a", hash, "cpu"),
                event(EventType::Stored, "a", other_hash, "cpu"),
            ],
        );
        assert!(cache.pool_pages(&prompt, &second, None, &pool).is_none());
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
        let adapter = Arc::new(MooncakeKvEventAdapter::new([&layout]));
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
        let prompt = [7; 65];
        let keys = binding.keys.generate_block_keys(&prompt);
        adapter.apply(
            1,
            [
                event(EventType::Cleared, "", [0; 32], ""),
                event(EventType::Stored, "a", keys[0], "cpu"),
                event(EventType::Stored, "a", keys[1], "cpu"),
                event(EventType::Stored, "a", keys[2], "disk"),
                event(EventType::Stored, "a", keys[3], "disk"),
                event(EventType::Stored, "b", keys[2], "disk"),
                event(EventType::Stored, "b", keys[3], "disk"),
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
        adapter.apply(2, [event(EventType::Removed, "a", keys[2], "disk")]);
        let matches = query();
        assert_eq!(matches.hits.len(), 1);
        assert_eq!(matches.hits[0].segments, [(0, 2)]);
        assert!(matches.store_disk_continuations.is_empty());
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
        let adapter = Arc::new(MooncakeKvEventAdapter::new([&layout]));
        let pool = adapter
            .register(layout, binding.index.clone(), None, 32, None)
            .unwrap();
        let binding = binding.with_pool_access(pool);
        let prompt = [7; 49];
        let keys = binding.keys.generate_block_keys(&prompt);
        adapter.apply(
            1,
            std::iter::once(event(EventType::Cleared, "", [0; 32], "")).chain(
                keys.iter()
                    .map(|&hash| event(EventType::Stored, "a", hash, "cpu")),
            ),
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
        let adapter = Arc::new(MooncakeKvEventAdapter::new([&layout]));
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

        // A publisher may start mid-stream. No event may supply credit
        // before the tenant becomes known-empty.
        adapter.apply(1, vec![event(EventType::Stored, "a", keys[0], "cpu")]);
        assert!(query(&mut RequestHashCache::default()).is_empty());
        adapter.apply(2, vec![event(EventType::Cleared, "", [0; 32], "")]);
        adapter.apply(
            3,
            vec![
                event(EventType::Stored, "a", keys[0], "cpu"),
                event(EventType::Stored, "b", keys[0], "cpu"),
                event(EventType::Stored, "a", keys[1], "cpu"),
            ],
        );
        assert!(query(&mut RequestHashCache::default()).is_empty());
        adapter.apply(4, vec![event(EventType::Stored, "b", keys[1], "cpu")]);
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
                event(EventType::Stored, "b", keys[1], "disk"),
                event(EventType::Removed, "b", keys[1], "cpu"),
                event(EventType::Removed, "b", keys[1], "cpu"),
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
        let future_store = event(EventType::Stored, "b", keys[1], "other");
        let mut keyless_store = event(EventType::Stored, "b", keys[1], "other");
        keyless_store.fields.object_key = None;
        adapter.apply(6, [future_store, keyless_store]);
        assert!(proofs.iter().all(|proof| !proof.is_revoked()));
        assert_eq!(
            query(&mut RequestHashCache::default())[0].tier,
            StorageTier::Disk
        );
        adapter.apply(7, vec![event(EventType::Removed, "b", keys[1], "other")]);
        assert!(proofs.iter().all(|proof| proof.is_revoked()));
        assert!(query(&mut RequestHashCache::default()).is_empty());
        adapter.apply(8, vec![event(EventType::Stored, "b", keys[1], "cpu")]);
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
                event(EventType::Removed, "a", keys[0], "cpu"),
                event(EventType::Stored, "a", long_keys[2], "cpu"),
                event(EventType::Stored, "b", long_keys[2], "cpu"),
                event(EventType::Stored, "a", long_keys[3], "cpu"),
                event(EventType::Stored, "b", long_keys[3], "cpu"),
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
        use EventType::{Cleared, Removed, Stored};

        let index = Arc::new(KvBlockIndexer::new());
        let mut layout = access(16);
        layout.groups.push(PoolGroup {
            group_idx: 1,
            chunk_tokens: 16,
            object_prefixes: vec!["a@state@".into()],
        });
        let adapter = Arc::new(MooncakeKvEventAdapter::new([&layout]));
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
        use EventType::{Cleared, Removed, Stored};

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
        let adapter = Arc::new(MooncakeKvEventAdapter::new([&layout]));
        let source = adapter
            .register(layout, index.clone(), None, 32, None)
            .unwrap();
        let mut binding = SourceBinding::new(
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

        let assert_boundary = |binding: &SourceBinding, tokens: u32| {
            let mut cache = RequestHashCache::default();
            cache.allow_pool = true;
            let (matches, _) = binding.pool_matches(&PROMPT, 16, None, &mut cache);
            let hits = matches.hits;
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].tier, StorageTier::External);
            assert_eq!(hits[0].segments, [(0, tokens / 16)]);
        };
        assert_boundary(&binding, 64);
        binding.partial_hash_hits = true;
        assert_boundary(&binding, 112);

        // h112 still exists, but it can't prove the missing h96 shard.
        adapter.apply(3, vec![event(Removed, "b", hashes[5], "cpu")]);
        assert_boundary(&binding, 64);
        adapter.apply(4, vec![event(Stored, "b", hashes[5], "cpu")]);
        assert_boundary(&binding, 112);

        adapter.apply(5, vec![event(Removed, "state-b", hashes[6], "cpu")]);
        assert_boundary(&binding, 64);
    }
}
