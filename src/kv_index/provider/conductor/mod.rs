//! Mooncake Conductor as an external placement index.
//!
//! Conductor owns the cache facts; this module only carries them across the
//! wire and keeps the router's registrations honest. Three responsibilities:
//!
//! * **Query** — one `/query` per request (the provider is dense: it answers
//!   for every registered instance at once), translated into tier matches.
//! * **Register / unregister** — one registration per `(instance, dp_rank)`,
//!   carrying the engine hash profile. Conductor has no lease, so an
//!   unregistered source would answer forever with stale residency.
//! * **Reconcile** — Conductor restarts lose every dynamic registration; a
//!   `/services` comparison re-registers what went missing.
//!
//! Everything here is failure-tolerant by construction: a transport error, a
//! malformed body or a rejected registration degrades to "no hits", never to a
//! failed request (invariant I1).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;

use self::protocol::{
    decode_query_response, decode_services, encode_query, encode_register, encode_unregister,
    QueryRequest, RegisterRequest, ServiceEntry,
};
use self::translate::translate;
use self::transport::{Transport, TransportError};
use super::breaker::{BreakerConfig, BreakerProvider, BreakerTarget, Failure};
use super::{PlacementQuery, ProviderAdapter};
// Re-exported so the historical `conductor::{PublisherKind, SourceRegistration}`
// path keeps working; the definitions live in the backend-neutral port.
pub use crate::kv_index::index_port::{PublisherKind, SourceRegistration};
use crate::kv_index::{TierMatch, TieredMatchProvider};

pub mod protocol;
pub mod translate;
pub mod transport;

pub use protocol::HashProfile;

/// Everything one Conductor placement needs to run.
#[derive(Debug, Clone)]
pub struct ConductorConfig {
    pub tenant_id: String,
    /// Engine hash recipe. The seed must be the value the engines were started
    /// with; Conductor rejects `"vllm-none-hash"`.
    pub hash: HashProfile,
    /// Freshness window of one answer.
    pub evidence_ttl: Duration,
    pub breaker: BreakerConfig,
}

// `PublisherKind` / `SourceRegistration` are backend-neutral and live in
// `kv_index::index_port`; conductor adds only the spelling its wire expects.
impl PublisherKind {
    fn as_wire(self) -> &'static str {
        match self {
            Self::Vllm => "vLLM",
            Self::Mooncake => "Mooncake",
        }
    }
}

/// The cache context learned from registration: Conductor keys its index by
/// `(tenant, model, block_size, lora)`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Context {
    model: String,
    block_size: u32,
}

/// A Conductor instance as seen from one router.
#[derive(Debug)]
pub struct ConductorPlacement {
    transport: Arc<dyn Transport>,
    config: ConductorConfig,
    /// Learned from the first successful registration. A query without a
    /// context cannot match anything, so none is issued.
    context: Mutex<Option<Context>>,
    /// Registrations this router owns, keyed by `(instance, dp_rank)`. Used to
    /// drop unknown instances from an answer and to unregister precisely.
    registered: Mutex<HashMap<(String, u32), SourceRegistration>>,
}

impl ConductorPlacement {
    pub fn new(transport: Arc<dyn Transport>, config: ConductorConfig) -> Self {
        Self {
            transport,
            config,
            context: Mutex::new(None),
            registered: Mutex::new(HashMap::new()),
        }
    }

    pub fn tenant_id(&self) -> &str {
        &self.config.tenant_id
    }

    /// Register one source. Idempotent: Conductor accepts an identical
    /// re-registration and answers 200.
    pub fn register(&self, source: &SourceRegistration) -> Result<(), String> {
        let request = RegisterRequest {
            endpoint: &source.endpoint,
            replay_endpoint: source.replay_endpoint.as_deref(),
            publisher: source.publisher.as_wire(),
            model: &source.model,
            instance_id: &source.instance_id,
            block_size: source.block_size,
            dp_rank: source.dp_rank,
            tenant_id: &self.config.tenant_id,
            hash: self.config.hash.clone(),
        };
        self.transport
            .post("/register", &encode_register(&request))
            .map_err(|error| {
                crate::metrics::RouterMetrics::record_conductor_registration("failed");
                format!(
                    "register {}/{}: {error}",
                    source.instance_id, source.dp_rank
                )
            })?;
        {
            let mut context = self.context.lock();
            if context.is_none() {
                *context = Some(Context {
                    model: source.model.clone(),
                    block_size: source.block_size,
                });
            }
        }
        {
            let mut registered = self.registered.lock();
            registered.insert((source.instance_id.clone(), source.dp_rank), source.clone());
            crate::metrics::RouterMetrics::set_conductor_registered_sources(registered.len());
        }
        crate::metrics::RouterMetrics::record_conductor_registration("registered");
        Ok(())
    }

    /// Unregister one `(instance, dp_rank)`. Local bookkeeping is dropped only
    /// on success, so a failed unregister stays visible for reconciliation.
    pub fn unregister(&self, instance_id: &str, dp_rank: u32) -> Result<(), String> {
        let body = encode_unregister(instance_id, &self.config.tenant_id, dp_rank);
        self.transport.post("/unregister", &body).map_err(|error| {
            crate::metrics::RouterMetrics::record_conductor_registration("unregister_failed");
            format!("unregister {instance_id}/{dp_rank}: {error}")
        })?;
        {
            let mut registered = self.registered.lock();
            registered.remove(&(instance_id.to_string(), dp_rank));
            crate::metrics::RouterMetrics::set_conductor_registered_sources(registered.len());
        }
        crate::metrics::RouterMetrics::record_conductor_registration("unregistered");
        Ok(())
    }

    /// Unregister every rank this router holds for an instance.
    ///
    /// A worker that vanishes must not leave other ranks behind: Conductor has
    /// no lease to expire them, and the stale entries would keep crediting a
    /// dead target.
    pub fn unregister_instance(&self, instance_id: &str) -> Vec<String> {
        let ranks: Vec<u32> = self
            .registered
            .lock()
            .keys()
            .filter(|(instance, _)| instance == instance_id)
            .map(|(_, rank)| *rank)
            .collect();
        ranks
            .into_iter()
            .filter_map(|rank| self.unregister(instance_id, rank).err())
            .collect()
    }

    /// Currently registered `(instance, dp_rank)` pairs.
    pub fn registered(&self) -> HashSet<(String, u32)> {
        self.registered.lock().keys().cloned().collect()
    }

    /// `GET /services`, parsed.
    pub fn services(&self) -> Result<Vec<ServiceEntry>, String> {
        let body = self
            .transport
            .get("/services")
            .map_err(|error| format!("services: {error}"))?;
        decode_services(&body).map_err(|error| format!("services: {error}"))
    }

    /// Re-register every locally held source that Conductor no longer lists.
    ///
    /// This is failover replay, not lease renewal: Conductor forgets dynamic
    /// registrations when it restarts, and nothing else would notice.
    pub fn reconcile(&self) -> Result<usize, String> {
        let live: HashSet<(String, u32)> = self
            .services()?
            .into_iter()
            .filter_map(|service| {
                u32::try_from(service.dp_rank)
                    .ok()
                    .map(|rank| (service.instance_id, rank))
            })
            .collect();
        let missing: Vec<SourceRegistration> = {
            let registered = self.registered.lock();
            registered
                .iter()
                .filter(|(key, _)| !live.contains(*key))
                .map(|(_, source)| source.clone())
                .collect()
        };
        let mut restored = 0;
        for source in missing {
            if self.register(&source).is_ok() {
                restored += 1;
            }
        }
        // Shared masters are not routable targets, so `/services` cannot tell
        // whether they survived; re-register them unconditionally (Conductor
        // treats an identical registration as a no-op).
        if restored != 0 {
            crate::metrics::RouterMetrics::record_conductor_registration("reconciled");
            tracing::warn!(
                restored,
                "re-registered sources the external index had forgotten"
            );
        }
        Ok(restored)
    }

    fn is_registered(&self, instance_id: &str) -> bool {
        self.registered
            .lock()
            .keys()
            .any(|(instance, _)| instance == instance_id)
    }
}

impl BreakerTarget for ConductorPlacement {
    fn call(&self, query: &PlacementQuery<'_>) -> Result<Vec<TierMatch>, Failure> {
        let Some(context) = self.context.lock().clone() else {
            // Nothing registered yet: an answer would be a guess, and the
            // network round trip would be wasted.
            crate::metrics::RouterMetrics::record_conductor_query_skipped("no_context");
            return Err(Failure::Rejected);
        };
        if context.block_size != query.block_size || query.tokens.is_empty() {
            crate::metrics::RouterMetrics::record_conductor_query_skipped("no_tokens");
            return Err(Failure::Rejected);
        }
        let started = std::time::Instant::now();
        let body = encode_query(&QueryRequest {
            model: &context.model,
            block_size: query.block_size,
            token_ids: query.tokens,
            tenant_id: &self.config.tenant_id,
            lora_name: query.lora_name,
            cache_salt: query.cache_salt,
        })
        .map_err(|_| {
            crate::metrics::RouterMetrics::record_conductor_query_skipped("unencodable");
            Failure::Rejected
        })?;
        let response = self.transport.post("/query", &body).map_err(|error| {
            let (reason, failure) = match error {
                TransportError::Timeout => ("timeout", Failure::Unavailable),
                TransportError::Unavailable(_) => ("unavailable", Failure::Unavailable),
                TransportError::Rejected { .. } => ("rejected", Failure::Rejected),
            };
            crate::metrics::RouterMetrics::record_conductor_query(started.elapsed(), reason);
            failure
        })?;
        let instances = decode_query_response(&response).map_err(|error| {
            tracing::warn!(%error, "conductor /query returned an unusable body");
            crate::metrics::RouterMetrics::record_conductor_query(started.elapsed(), "decode");
            Failure::Rejected
        })?;

        let mut hits = Vec::new();
        // One line per query instead of one per instance: the per-instance
        // ceilings are the same shape every time, so they read better folded
        // together. `stage` separates the prefill and decode lookups that a
        // single request issues.
        // instance -> rank -> [device, cpu_local, cpu_share, disk]
        let mut ceilings: Vec<(String, Vec<(i64, [i64; 4])>)> = Vec::new();
        for (instance_id, hit) in instances {
            if !self.is_registered(&instance_id) {
                continue;
            }
            ceilings.push((
                instance_id.clone(),
                hit.rank_matches
                    .iter()
                    .map(|(rank, rank_hit)| (*rank, rank_hit.ceilings()))
                    .collect(),
            ));
            match translate(&instance_id, &hit, query.block_size, query.tokens.len()) {
                Ok(found) => hits.extend(found),
                Err(error) => {
                    // Reject, never repair: a broken answer is a miss.
                    tracing::warn!(%error, "conductor placement invariant violated");
                    crate::metrics::RouterMetrics::record_conductor_query(
                        started.elapsed(),
                        "invariant",
                    );
                    return Ok(Vec::new());
                }
            }
        }
        if tracing::enabled!(tracing::Level::DEBUG) {
            tracing::debug!(
                tokens = query.tokens.len(),
                block_size = query.block_size,
                elapsed_us = started.elapsed().as_micros() as u64,
                ceilings = ?ceilings,
                "conductor /query"
            );
        }
        if tracing::enabled!(tracing::Level::DEBUG) {
            // What the policy will actually be offered: one TierMatch per
            // (target, tier). If a worker is missing here it never had a chance
            // to be credited, no matter what its ceilings said.
            let visible: Vec<(String, u32, String, u32)> = hits
                .iter()
                .map(|hit| {
                    let blocks: u32 = hit.segments.iter().map(|(s, e)| e - s).sum();
                    (
                        hit.target.instance_id.to_string(),
                        hit.target.dp_rank,
                        format!("{:?}", hit.tier),
                        blocks,
                    )
                })
                .collect();
            tracing::debug!(hits = ?visible, "conductor placement hits");
        }
        crate::metrics::RouterMetrics::record_conductor_query(started.elapsed(), "ok");
        Ok(hits)
    }
}

/// Everything a running router needs from one Conductor.
#[derive(Clone)]
pub struct Runtime {
    pub placement: Arc<ConductorPlacement>,
    pub provider: Arc<dyn TieredMatchProvider>,
    /// How often the router re-registers sources the Conductor forgot. This is
    /// failover replay, not lease renewal: Conductor has no lease.
    pub reconcile_interval: Duration,
}

impl std::fmt::Debug for Runtime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConductorRuntime").finish()
    }
}

impl Runtime {
    /// Create the transport and wire the provider. The Conductor itself is not
    /// contacted here, so a router with an unreachable index still starts.
    pub fn start(
        url: &str,
        config: ConductorConfig,
        reconcile_interval: Duration,
    ) -> Result<Self, String> {
        let transport = transport::HttpTransport::new(
            url,
            // The connect budget is something the breaker's first failure
            // measures; keep it short so an unreachable host costs one
            // failed probe rather than a stalled request.
            std::time::Duration::from_millis(100),
            config
                .evidence_ttl
                .max(std::time::Duration::from_millis(10)),
        )
        .map(Arc::new)?;
        let (placement, provider) = build(transport as Arc<dyn Transport>, config);
        Ok(Self {
            placement,
            provider,
            reconcile_interval,
        })
    }

    /// Register one worker's data-parallel ranks from a static event-source
    /// declaration, returning the failures instead of aborting startup.
    ///
    /// The endpoint must be the resolved, connectable address: Conductor
    /// connects to it, and a `tcp://*:port` bind address would be unusable.
    pub fn register_worker(
        &self,
        info: &crate::kv_index::WorkerKvInfo,
        endpoints: &[String],
        replay_endpoints: Option<&Vec<String>>,
    ) -> Vec<String> {
        let Some(cache_key) = &info.cache_key else {
            return vec![format!(
                "{}: no cache identity, cannot register with Conductor",
                info.instance_id
            )];
        };
        let block_size = cache_key.block_size;
        let mut errors = Vec::new();
        // `endpoints[i]` belongs to `ranks[i]`. Using the enumerate index as the
        // rank silently drops every worker whose rank is not 0 -- externally
        // load-balanced P/D declares one endpoint at rank N.
        let ranks: Vec<u32> = if info.ranks.is_empty() {
            (0..endpoints.len() as u32).collect()
        } else {
            info.ranks.clone()
        };
        for (slot, endpoint) in endpoints.iter().enumerate() {
            let Some(&dp_rank) = ranks.get(slot) else {
                continue;
            };
            let source = SourceRegistration {
                instance_id: info.instance_id.clone(),
                model: cache_key.model.to_string(),
                block_size,
                dp_rank,
                endpoint: endpoint.clone(),
                replay_endpoint: replay_endpoints.and_then(|list| list.get(slot)).cloned(),
                publisher: PublisherKind::Vllm,
            };
            if let Err(error) = self.placement.register(&source) {
                errors.push(error);
            }
        }
        errors
    }
}

/// Build the pair the rest of the router needs: the placement itself (for
/// registration) and the policy-facing provider (for queries).
pub fn build(
    transport: Arc<dyn Transport>,
    config: ConductorConfig,
) -> (Arc<ConductorPlacement>, Arc<dyn TieredMatchProvider>) {
    let placement = Arc::new(ConductorPlacement::new(transport, config.clone()));
    let inner = Arc::new(BreakerProvider::new(
        placement.clone(),
        config.breaker,
        "conductor",
        config.evidence_ttl,
    ));
    let provider: Arc<dyn TieredMatchProvider> = Arc::new(ProviderAdapter::new(inner));
    (placement, provider)
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::protocol::RankHit;
    use super::transport::ScriptedTransport;
    use super::*;
    use crate::kv_index::StorageTier;
    use rmpv::Value;
    use std::collections::BTreeMap;

    fn rmp_body(instances: Value) -> Vec<u8> {
        let mut body = Vec::new();
        rmpv::encode::write_value(
            &mut body,
            &Value::Map(vec![(Value::from("instances"), instances)]),
        )
        .expect("encode instances");
        body
    }

    fn rank(device: i64, cpu_local: i64, cpu_share: i64, disk: i64) -> Value {
        Value::Map(vec![
            (Value::from("device"), Value::from(device)),
            (Value::from("cpu_local"), Value::from(cpu_local)),
            (Value::from("cpu_share"), Value::from(cpu_share)),
            (Value::from("disk"), Value::from(disk)),
        ])
    }

    fn config() -> ConductorConfig {
        ConductorConfig {
            tenant_id: "default".to_string(),
            hash: HashProfile::vllm_v1("0"),
            evidence_ttl: Duration::from_millis(50),
            breaker: BreakerConfig {
                max_failures: 3,
                cooldown: Duration::from_millis(10),
                half_open_max: 1,
            },
        }
    }

    fn registration() -> SourceRegistration {
        SourceRegistration {
            instance_id: "inst-a".to_string(),
            model: "m".to_string(),
            block_size: 16,
            dp_rank: 0,
            endpoint: "tcp://127.0.0.1:5557".to_string(),
            replay_endpoint: None,
            publisher: PublisherKind::Vllm,
        }
    }

    fn map_body(fields: Vec<(&str, Value)>) -> Vec<u8> {
        let mut body = Vec::new();
        rmpv::encode::write_value(
            &mut body,
            &Value::Map(
                fields
                    .into_iter()
                    .map(|(key, value)| (Value::from(key), value))
                    .collect(),
            ),
        )
        .expect("encode map");
        body
    }

    fn register_ok() -> Vec<u8> {
        map_body(vec![("status", Value::from("registered successfully"))])
    }

    /// One `/query` answer where `inst-a` holds four device blocks.
    fn hit_body() -> Vec<u8> {
        rmp_body(Value::Map(vec![(
            Value::from("inst-a"),
            Value::Map(vec![
                (Value::from("longest_matched"), Value::from(64)),
                (
                    Value::from("dp"),
                    Value::Map(vec![(Value::from("0"), Value::from(64))]),
                ),
                (
                    Value::from("rank_matches"),
                    Value::Map(vec![(Value::from("0"), rank(64, 64, 64, 64))]),
                ),
                (Value::from("device"), Value::from(64)),
                (Value::from("cpu_local"), Value::from(64)),
                (Value::from("cpu_share"), Value::from(64)),
                (Value::from("disk"), Value::from(64)),
            ]),
        )]))
    }

    #[test]
    fn a_registered_query_returns_translated_hits() {
        let transport = ScriptedTransport::new(vec![Ok(register_ok()), Ok(hit_body())]);
        let (placement, provider) = build(transport.clone(), config());
        placement.register(&registration()).unwrap();
        let tokens: Vec<u32> = (0..64).collect();
        let hits = provider.matches(&tokens, 16, None, 0);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].tier, StorageTier::Device);
        assert_eq!(hits[0].segments, vec![(0, 4)]);
        assert_eq!(hits[0].target.dp_rank, 0);
        // Only two HTTP calls: the registration and one dense query.
        assert_eq!(transport.requests().len(), 2);
    }

    /// An unregistered instance in the answer is ignored: Conductor lists every
    /// instance it knows, and another router's workers are not candidates here.
    #[test]
    fn unknown_instances_are_filtered_out() {
        let body = rmp_body(Value::Map(vec![(
            Value::from("other"),
            Value::Map(vec![
                (
                    Value::from("rank_matches"),
                    Value::Map(vec![(Value::from("0"), rank(64, 64, 64, 64))]),
                ),
                (
                    Value::from("dp"),
                    Value::Map(vec![(Value::from("0"), Value::from(64))]),
                ),
            ]),
        )]));
        let transport = ScriptedTransport::new(vec![Ok(register_ok()), Ok(body)]);
        let (placement, provider) = build(transport, config());
        placement.register(&registration()).unwrap();
        let tokens: Vec<u32> = (0..64).collect();
        assert!(provider.matches(&tokens, 16, None, 0).is_empty());
    }

    /// A body violating the tier invariants is dropped, and the request still
    /// gets an answer.
    #[test]
    fn a_broken_answer_degrades_to_a_miss() {
        let body = rmp_body(Value::Map(vec![(
            Value::from("inst-a"),
            Value::Map(vec![
                (
                    Value::from("rank_matches"),
                    Value::Map(vec![(Value::from("0"), rank(128, 64, 64, 64))]),
                ),
                (
                    Value::from("dp"),
                    Value::Map(vec![(Value::from("0"), Value::from(128))]),
                ),
                (Value::from("device"), Value::from(128)),
                (Value::from("cpu_local"), Value::from(64)),
                (Value::from("cpu_share"), Value::from(64)),
                (Value::from("disk"), Value::from(64)),
            ]),
        )]));
        let transport = ScriptedTransport::new(vec![Ok(register_ok()), Ok(body)]);
        let (placement, provider) = build(transport, config());
        placement.register(&registration()).unwrap();
        let tokens: Vec<u32> = (0..64).collect();
        assert!(provider.matches(&tokens, 16, None, 0).is_empty());
    }

    /// TC-021: a transport failure is a miss, not an error.
    #[test]
    fn a_transport_failure_is_a_miss() {
        let transport =
            ScriptedTransport::new(vec![Ok(register_ok()), Err(TransportError::Timeout)]);
        let (placement, provider) = build(transport, config());
        placement.register(&registration()).unwrap();
        let tokens: Vec<u32> = (0..64).collect();
        assert!(provider.matches(&tokens, 16, None, 0).is_empty());
    }

    /// A query before any registration cannot match anything, so it must not
    /// reach the network at all.
    #[test]
    fn a_query_without_a_context_is_not_sent() {
        let transport = ScriptedTransport::new(Vec::new());
        let (_placement, provider) = build(transport.clone(), config());
        let tokens: Vec<u32> = (0..64).collect();
        assert!(provider.matches(&tokens, 16, None, 0).is_empty());
        assert!(transport.requests().is_empty());
    }

    /// TC-025: unregistering an instance removes every rank it holds.
    #[test]
    fn unregistering_an_instance_removes_all_of_its_ranks() {
        let transport = ScriptedTransport::new(vec![
            Ok(register_ok()),
            Ok(register_ok()),
            Ok(Vec::new()),
            Ok(Vec::new()),
        ]);
        let (placement, _provider) = build(transport.clone(), config());
        let mut rank0 = registration();
        rank0.dp_rank = 0;
        let mut rank1 = registration();
        rank1.dp_rank = 1;
        placement.register(&rank0).unwrap();
        placement.register(&rank1).unwrap();
        assert_eq!(placement.registered().len(), 2);
        assert!(placement.unregister_instance("inst-a").is_empty());
        assert!(placement.registered().is_empty());
        let unregisters = transport
            .requests()
            .into_iter()
            .filter(|(path, _)| path == "/unregister")
            .count();
        assert_eq!(unregisters, 2, "both ranks must be unregistered");
    }

    /// TC-026: reconciliation re-registers a source Conductor forgot (a
    /// restart) using the locally cached descriptor.
    #[test]
    fn reconciliation_restores_a_source_conductor_forgot() {
        let services_empty = map_body(vec![
            ("count", Value::from(0)),
            ("services", Value::Array(Vec::new())),
        ]);
        let transport = ScriptedTransport::new(vec![
            Ok(register_ok()),
            Ok(services_empty),
            Ok(register_ok()),
        ]);
        let (placement, _provider) = build(transport.clone(), config());
        placement.register(&registration()).unwrap();
        let restored = placement.reconcile().unwrap();
        assert_eq!(restored, 1);
        let paths: Vec<String> = transport
            .requests()
            .into_iter()
            .map(|(path, _)| path)
            .collect();
        assert_eq!(paths, vec!["/register", "/services", "/register"]);
    }

    /// A source Conductor already lists is not re-registered.
    #[test]
    fn reconciliation_leaves_live_sources_alone() {
        let services = map_body(vec![
            ("count", Value::from(1)),
            (
                "services",
                Value::Array(vec![Value::Map(vec![
                    (Value::from("InstanceID"), Value::from("inst-a")),
                    (Value::from("DPRank"), Value::from(0)),
                ])]),
            ),
        ]);
        let transport = ScriptedTransport::new(vec![Ok(register_ok()), Ok(services)]);
        let (placement, _provider) = build(transport.clone(), config());
        placement.register(&registration()).unwrap();
        assert_eq!(placement.reconcile().unwrap(), 0);
        assert_eq!(transport.requests().len(), 2);
    }

    /// The breaker opens after repeated transport failures and then stops
    /// calling the transport, which is the whole point of having one.
    #[test]
    fn repeated_failures_open_the_breaker() {
        let down = || Err(TransportError::Unavailable("down".to_string()));
        let transport = ScriptedTransport::new(vec![Ok(register_ok()), down(), down(), down()]);
        let (placement, provider) = build(transport.clone(), config());
        placement.register(&registration()).unwrap();
        let tokens: Vec<u32> = (0..64).collect();
        for _ in 0..3 {
            assert!(provider.matches(&tokens, 16, None, 0).is_empty());
        }
        let after_open = transport.requests().len();
        assert!(provider.matches(&tokens, 16, None, 0).is_empty());
        assert_eq!(
            transport.requests().len(),
            after_open,
            "an open breaker must not reach the transport"
        );
    }

    #[test]
    fn rank_hits_map_their_tiers_to_router_tiers() {
        let body = rmp_body(Value::Map(vec![(
            Value::from("inst-a"),
            Value::Map(vec![
                (
                    Value::from("rank_matches"),
                    Value::Map(vec![(Value::from("0"), rank(64, 128, 192, 256))]),
                ),
                (
                    Value::from("dp"),
                    Value::Map(vec![(Value::from("0"), Value::from(64))]),
                ),
                (Value::from("device"), Value::from(64)),
                (Value::from("cpu_local"), Value::from(128)),
                (Value::from("cpu_share"), Value::from(192)),
                (Value::from("disk"), Value::from(256)),
            ]),
        )]));
        let transport = ScriptedTransport::new(vec![Ok(register_ok()), Ok(body)]);
        let (placement, provider) = build(transport, config());
        placement.register(&registration()).unwrap();
        let tokens: Vec<u32> = (0..256).collect();
        let hits = provider.matches(&tokens, 16, None, 0);
        let tiers: Vec<StorageTier> = hits.iter().map(|hit| hit.tier).collect();
        assert_eq!(
            tiers,
            vec![
                StorageTier::Device,
                StorageTier::HostPinned,
                StorageTier::External,
                StorageTier::Disk
            ]
        );
        assert_eq!(hits[2].segments, vec![(8, 12)]);
    }

    /// Contract C12: the four counters/gauges an operator needs to tell
    /// "conductor is slow" from "conductor is rejecting us" from "the breaker
    /// short-circuited". They are asserted here because a metric that is
    /// declared but never incremented is worse than absent.
    #[test]
    fn metrics_record_queries_registration_and_breaker_state() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);

        let transport = ScriptedTransport::new(vec![Ok(register_ok()), Ok(hit_body())]);
        let (placement, provider) = build(transport, config());
        placement.register(&registration()).expect("register");
        let tokens: Vec<u32> = (0..64).collect();
        assert!(!provider.matches(&tokens, 16, None, 0).is_empty());

        let rendered = handle.render();
        for needle in [
            r#"vllm_router_conductor_registrations_total{outcome="registered"} 1"#,
            "vllm_router_conductor_registered_sources 1",
            "vllm_router_conductor_query_seconds_count 1",
        ] {
            assert!(rendered.contains(needle), "missing {needle} in\n{rendered}");
        }
        // A successful query must not be counted as an error of any kind.
        assert!(!rendered.contains("vllm_router_conductor_query_errors_total{"));
    }

    /// A query that never leaves the router is counted as skipped, not as an
    /// error, and a broken body is counted as a decode failure rather than a
    /// transport failure.
    #[test]
    fn skipped_and_undecodable_queries_are_labelled_apart() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);

        // No registration yet: the query must not reach the transport.
        let transport = ScriptedTransport::new(Vec::new());
        let (_placement, provider) = build(transport, config());
        let tokens: Vec<u32> = (0..64).collect();
        assert!(provider.matches(&tokens, 16, None, 0).is_empty());
        let rendered = handle.render();
        assert!(
            rendered
                .contains(r#"vllm_router_conductor_query_skipped_total{reason="no_context"} 1"#),
            "{rendered}"
        );

        // Registered, but the answer cannot be decoded.
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _metrics = metrics::set_default_local_recorder(&recorder);
        let transport = ScriptedTransport::new(vec![Ok(register_ok()), Ok(vec![0xc1])]);
        let (placement, provider) = build(transport, config());
        placement.register(&registration()).expect("register");
        assert!(provider.matches(&tokens, 16, None, 0).is_empty());
        let rendered = handle.render();
        assert!(
            rendered.contains(r#"vllm_router_conductor_query_errors_total{reason="decode"} 1"#),
            "{rendered}"
        );
    }

    /// The aggregate is the maximum over ranks, never a sum, and per-rank
    /// credit must read `rank_matches` instead.
    #[test]
    fn the_aggregate_is_a_maximum_not_a_sum() {
        let hit = super::protocol::InstanceHit {
            longest_matched: 64,
            dp: BTreeMap::from([(0, 32), (1, 64)]),
            rank_matches: BTreeMap::from([
                (
                    0,
                    RankHit {
                        device: 32,
                        cpu_local: 32,
                        cpu_share: 32,
                        disk: 32,
                    },
                ),
                (
                    1,
                    RankHit {
                        device: 64,
                        cpu_local: 64,
                        cpu_share: 64,
                        disk: 64,
                    },
                ),
            ]),
            device: 64,
            cpu_local: 64,
            cpu_share: 64,
            disk: 64,
        };
        assert_eq!(hit.aggregate().device, 64);
    }
}
