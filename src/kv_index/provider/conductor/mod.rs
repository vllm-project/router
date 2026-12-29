//! Mooncake Conductor as an external placement index.
//!
//! Conductor owns the cache facts; this module only carries them across the
//! wire and keeps the router's registrations honest. Three responsibilities:
//!
//! * **Query** — one `/query` per `(model, block_size)` context the router
//!   registered (the provider is dense: it answers for every registered
//!   instance at once), translated into tier matches.
//! * **Register / unregister** — one registration per `(instance, dp_rank)`,
//!   carrying the engine hash profile. Conductor has no lease, so an
//!   unregistered source would answer forever with stale residency.
//! * **Reconcile** — Conductor restarts lose every dynamic registration; a
//!   `/services` comparison re-registers what went missing, including sources
//!   whose first registration failed.
//!
//! Everything here is failure-tolerant by construction: a transport error, a
//! malformed body or a rejected registration degrades to "no hits", never to a
//! failed request.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use self::protocol::{
    decode_query_response, decode_services, encode_query, encode_register, encode_unregister,
    QueryRequest, RegisterRequest, ServiceEntry,
};
use self::translate::translate;
use self::transport::{Transport, TransportError};
use super::breaker::{Breaker, BreakerConfig, BreakerTarget, CircuitState, Failure};
use super::{PlacementQuery, ProviderAdapter};
use crate::kv_index::{TierMatch, TieredMatchProvider};

pub mod protocol;
pub mod registration;
pub mod translate;
pub mod transport;

pub use protocol::HashProfile;
pub use registration::{registrations_for, ExternalRegistrations, RegistrationIdentity};

/// Budget for control-plane calls (`/register`, `/unregister`, `/services`).
/// Query calls use the evidence TTL instead, so a hit can never be credited
/// after it expired.
const CONTROL_TIMEOUT: Duration = Duration::from_millis(1000);

/// Who publishes the KV events this registration covers.
///
/// The router only forwards this identity; it does not interpret the events.
/// The wire spelling is a property of the backend and stays here.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PublisherKind {
    #[default]
    Vllm,
    Mooncake,
}

/// One engine's KV event source, as the router declared it.
///
/// This is the router's statement of intent, not an observation: it is derived
/// from launch parameters (`--pd-kv-events` and friends), so it is available
/// before the engine has been probed. Conductor registers it and, from then on,
/// answers placement questions about `instance_id` / `dp_rank`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceRegistration {
    pub instance_id: String,
    pub model: String,
    pub block_size: u32,
    pub dp_rank: u32,
    /// Resolved, connectable `tcp://host:port` of the worker's KV publisher.
    /// A bind address such as `tcp://*:5557` names no reachable peer, so the
    /// caller must resolve it before registering.
    pub endpoint: String,
    /// Where this worker replays KV events it did not produce. Present for
    /// engines that consume another engine's KV (the decode side of a
    /// separated pool); absent for producers.
    pub replay_endpoint: Option<String>,
    pub publisher: PublisherKind,
}

/// Everything one Conductor placement needs to run.
#[derive(Debug, Clone)]
pub struct ConductorConfig {
    pub tenant_id: String,
    /// Engine hash recipe. The seed must be the value the engines were started
    /// with; Conductor rejects `"vllm-none-hash"`.
    pub hash: HashProfile,
    /// Freshness window of one answer; also the query budget.
    pub evidence_ttl: Duration,
    pub breaker: BreakerConfig,
}

impl PublisherKind {
    fn as_wire(self) -> &'static str {
        match self {
            Self::Vllm => "vLLM",
            Self::Mooncake => "Mooncake",
        }
    }
}

/// Registrations this router owns and the removals it still wants to complete.
#[derive(Debug, Default)]
struct Registrations {
    /// Sources we want registered, including ones whose last attempt failed.
    /// Reconciliation replays every entry Conductor does not list.
    desired: HashMap<(String, u32), SourceRegistration>,
    /// Sources whose last register succeeded (what metrics report).
    confirmed: HashSet<(String, u32)>,
    /// Sources whose unregister failed and still need to be dropped.
    pending_removal: HashSet<(String, u32)>,
    /// Sources whose last register failed and must be retried even when the
    /// key is still listed (for example after a descriptor change).
    retry: HashSet<(String, u32)>,
    /// Sources for which a /register call was attempted, even if its response
    /// was lost. Removal must still try /unregister because it may have landed.
    attempted: HashSet<(String, u32)>,
}

/// A Conductor instance as seen from one router.
#[derive(Debug)]
pub struct ConductorPlacement {
    transport: Arc<dyn Transport>,
    config: ConductorConfig,
    registrations: Mutex<Registrations>,
}

impl ConductorPlacement {
    pub fn new(transport: Arc<dyn Transport>, config: ConductorConfig) -> Self {
        Self {
            transport,
            config,
            registrations: Mutex::new(Registrations::default()),
        }
    }

    pub fn configured_hash_seed(&self) -> &str {
        &self.config.hash.python_hash_seed
    }

    /// Register one source. Idempotent: Conductor accepts an identical
    /// re-registration and answers 200.
    pub fn register(&self, source: &SourceRegistration) -> Result<(), String> {
        let key = (source.instance_id.clone(), source.dp_rank);
        // Record intent before the call so a failed registration is retried by
        // reconciliation instead of being forgotten. A re-added source must not
        // stay in pending_removal while it is desired again.
        {
            let mut registrations = self.registrations.lock();
            registrations.desired.insert(key.clone(), source.clone());
            registrations.pending_removal.remove(&key);
            registrations.attempted.insert(key.clone());
        }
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
        if let Err(error) =
            self.transport
                .post_within("/register", &encode_register(&request), CONTROL_TIMEOUT)
        {
            self.registrations.lock().retry.insert(key.clone());
            crate::metrics::RouterMetrics::record_conductor_registration("failed");
            return Err(format!(
                "register {}/{}: {error}",
                source.instance_id, source.dp_rank
            ));
        }
        {
            let mut registrations = self.registrations.lock();
            registrations.confirmed.insert(key.clone());
            registrations.retry.remove(&key);
            crate::metrics::RouterMetrics::set_conductor_registered_sources(
                registrations.confirmed.len(),
            );
        }
        crate::metrics::RouterMetrics::record_conductor_registration("registered");
        Ok(())
    }

    /// Unregister one `(instance, dp_rank)`. A source that never landed is
    /// forgotten locally without a network call; a failed unregister stays
    /// pending so reconciliation retries it.
    pub fn unregister(&self, instance_id: &str, dp_rank: u32) -> Result<(), String> {
        let key = (instance_id.to_string(), dp_rank);
        let landed = {
            let mut registrations = self.registrations.lock();
            registrations.desired.remove(&key);
            registrations.retry.remove(&key);
            let landed =
                registrations.confirmed.contains(&key) || registrations.attempted.contains(&key);
            if !landed {
                registrations.pending_removal.remove(&key);
                registrations.attempted.remove(&key);
            }
            landed
        };
        if !landed {
            return Ok(());
        }
        let body = encode_unregister(instance_id, &self.config.tenant_id, dp_rank);
        let result = self
            .transport
            .post_within("/unregister", &body, CONTROL_TIMEOUT);
        // Conductor answers 404 when it no longer knows the source; the removal
        // goal is already met, so a retry could never succeed. Only real
        // failures stay pending for reconciliation.
        let removed = matches!(
            &result,
            Ok(_) | Err(TransportError::Rejected { status: 404, .. })
        );
        if removed {
            let mut registrations = self.registrations.lock();
            registrations.confirmed.remove(&key);
            registrations.pending_removal.remove(&key);
            registrations.attempted.remove(&key);
            crate::metrics::RouterMetrics::set_conductor_registered_sources(
                registrations.confirmed.len(),
            );
            crate::metrics::RouterMetrics::record_conductor_registration("unregistered");
            Ok(())
        } else {
            let error = result.expect_err("!removed means Err");
            let mut registrations = self.registrations.lock();
            registrations.pending_removal.insert(key);
            crate::metrics::RouterMetrics::record_conductor_registration("unregister_failed");
            Err(format!("unregister {instance_id}/{dp_rank}: {error}"))
        }
    }

    /// Unregister every rank this router holds for an instance.
    fn unregister_instance(&self, instance_id: &str) -> Vec<String> {
        let keys: Vec<(String, u32)> = {
            let registrations = self.registrations.lock();
            let wanted = registrations
                .desired
                .keys()
                .chain(registrations.confirmed.iter())
                .chain(registrations.pending_removal.iter())
                .filter(|(instance, _)| instance == instance_id)
                .cloned()
                .collect::<HashSet<_>>();
            let mut keys: Vec<_> = wanted.into_iter().collect();
            keys.sort_unstable();
            keys
        };
        keys.into_iter()
            .filter_map(|(instance, rank)| self.unregister(&instance, rank).err())
            .collect()
    }

    /// Unregister ranks this router holds for an instance that are not in
    /// `keep`. A registration with a changed rank set must retract the old
    /// ranks rather than only add the new ones.
    fn unregister_ranks_except(&self, instance_id: &str, keep: &HashSet<u32>) -> Vec<String> {
        let keys: Vec<(String, u32)> = {
            let registrations = self.registrations.lock();
            let wanted = registrations
                .desired
                .keys()
                .chain(registrations.confirmed.iter())
                .chain(registrations.pending_removal.iter())
                .filter(|(instance, rank)| instance == instance_id && !keep.contains(rank))
                .cloned()
                .collect::<HashSet<_>>();
            let mut keys: Vec<_> = wanted.into_iter().collect();
            keys.sort_unstable();
            keys
        };
        keys.into_iter()
            .filter_map(|(instance, rank)| self.unregister(&instance, rank).err())
            .collect()
    }

    /// Currently registered `(instance, dp_rank)` pairs.
    pub fn registered(&self) -> HashSet<(String, u32)> {
        self.registrations.lock().confirmed.clone()
    }

    /// `GET /services`, parsed.
    pub fn services(&self) -> Result<Vec<ServiceEntry>, String> {
        let body = self
            .transport
            .get_within("/services", CONTROL_TIMEOUT)
            .map_err(|error| format!("services: {error}"))?;
        decode_services(&body).map_err(|error| format!("services: {error}"))
    }

    /// Re-register every source Conductor no longer lists and retry failed
    /// unregisters.
    ///
    /// This is failover replay, not lease renewal: Conductor forgets dynamic
    /// registrations when it restarts, and nothing else would notice.
    pub fn reconcile(&self) -> Result<usize, String> {
        let live: HashSet<(String, u32)> = self
            .services()?
            .into_iter()
            .filter(|service| service.tenant_id == self.config.tenant_id)
            .filter_map(|service| {
                u32::try_from(service.dp_rank)
                    .ok()
                    .map(|rank| (service.instance_id, rank))
            })
            .collect();
        let (to_register, to_remove): (Vec<SourceRegistration>, Vec<(String, u32)>) = {
            let registrations = self.registrations.lock();
            (
                registrations
                    .desired
                    .iter()
                    .filter(|(key, _)| !live.contains(*key) || registrations.retry.contains(*key))
                    .map(|(_, source)| source.clone())
                    .collect(),
                registrations.pending_removal.iter().cloned().collect(),
            )
        };
        let mut restored = 0;
        for source in to_register {
            if self.register(&source).is_ok() {
                restored += 1;
            }
        }
        for (instance, rank) in to_remove {
            if let Err(error) = self.unregister(&instance, rank) {
                tracing::warn!(%error, instance = %instance, rank, "conductor unregister retry failed");
            }
        }
        if restored != 0 {
            crate::metrics::RouterMetrics::record_conductor_registration("reconciled");
            tracing::warn!(
                restored,
                "re-registered sources the external index had forgotten"
            );
        }
        Ok(restored)
    }

    fn is_registered(&self, instance_id: &str, dp_rank: u32) -> bool {
        let registrations = self.registrations.lock();
        let key = (instance_id.to_string(), dp_rank);
        registrations.confirmed.contains(&key)
            && registrations.desired.contains_key(&key)
            && !registrations.pending_removal.contains(&key)
    }
}

impl BreakerTarget for ConductorPlacement {
    fn call(&self, query: &PlacementQuery<'_>) -> Result<Vec<TierMatch>, Failure> {
        if query.tokens.is_empty() {
            crate::metrics::RouterMetrics::record_conductor_query_skipped("no_tokens");
            return Err(Failure::Local);
        }
        let registered_models: HashSet<String> = {
            let registrations = self.registrations.lock();
            let mut models = HashSet::new();
            for key in &registrations.confirmed {
                if let Some(source) = registrations.desired.get(key) {
                    if source.block_size == query.block_size {
                        models.insert(source.model.clone());
                    }
                }
            }
            models
        };
        let contexts: Vec<String> = match query.model {
            Some(model) if registered_models.contains(model) => vec![model.to_string()],
            Some(_) => Vec::new(),
            None => registered_models.into_iter().collect(),
        };
        if contexts.is_empty() {
            // No confirmed source with this block size: an answer would be a guess.
            crate::metrics::RouterMetrics::record_conductor_query_skipped("no_context");
            return Err(Failure::Local);
        }
        let mut prepared = Vec::with_capacity(contexts.len());
        for model in contexts {
            let body = match encode_query(&QueryRequest {
                model: &model,
                block_size: query.block_size,
                token_ids: query.tokens,
                tenant_id: &self.config.tenant_id,
                lora_name: query.lora_name,
            }) {
                Ok(body) => body,
                Err(_) => {
                    crate::metrics::RouterMetrics::record_conductor_query_skipped("unencodable");
                    return Err(Failure::Local);
                }
            };
            prepared.push((model, body));
        }
        // One shared deadline across every context; a slow model must not
        // multiply the request-path budget.
        let Some(deadline) = Instant::now().checked_add(self.config.evidence_ttl) else {
            return Err(Failure::Local);
        };
        let results: Vec<(String, Instant, Result<Vec<u8>, TransportError>)> =
            if prepared.len() == 1 {
                let (model, body) = prepared
                    .into_iter()
                    .next()
                    .expect("prepared has one context");
                let started = Instant::now();
                let remaining = deadline.saturating_duration_since(Instant::now());
                let result = if remaining.is_zero() {
                    Err(TransportError::Overloaded)
                } else {
                    self.transport.post_within("/query", &body, remaining)
                };
                vec![(model, started, result)]
            } else {
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(prepared.len());
                    for (model, body) in prepared {
                        let transport = self.transport.clone();
                        handles.push(scope.spawn(move || {
                            let started = Instant::now();
                            let remaining = deadline.saturating_duration_since(Instant::now());
                            let result = if remaining.is_zero() {
                                Err(TransportError::Overloaded)
                            } else {
                                transport.post_within("/query", &body, remaining)
                            };
                            (model, started, result)
                        }));
                    }
                    handles
                        .into_iter()
                        .map(|handle| {
                            handle.join().unwrap_or_else(|_| {
                                (
                                    String::new(),
                                    Instant::now(),
                                    Err(TransportError::Unavailable(
                                        "conductor query worker panicked".to_string(),
                                    )),
                                )
                            })
                        })
                        .collect()
                })
            };
        let mut hits = Vec::new();
        let mut any_success = false;
        let mut health_failure = false;
        let mut other_failure = false;
        let mut local_failure = false;
        for (model, started, result) in results {
            let elapsed = started.elapsed();
            match result {
                Ok(response) => {
                    any_success = true;
                    match decode_query_response(&response) {
                        Ok(instances) => {
                            for (instance_id, hit) in instances {
                                match translate(
                                    &instance_id,
                                    &hit,
                                    query.block_size,
                                    query.tokens.len(),
                                ) {
                                    Ok(found) => {
                                        for found in found {
                                            if self.is_registered(
                                                found.target.instance_id.as_ref(),
                                                found.target.dp_rank,
                                            ) {
                                                hits.push(found);
                                            }
                                        }
                                    }
                                    Err(error) => {
                                        // Reject the offending instance, not the whole
                                        // answer: one bad instance must not hide the
                                        // usable ones.
                                        tracing::warn!(
                                            %error,
                                            %model,
                                            "conductor placement invariant violated"
                                        );
                                        crate::metrics::RouterMetrics::record_conductor_query(
                                            elapsed,
                                            "invariant",
                                        );
                                    }
                                }
                            }
                            crate::metrics::RouterMetrics::record_conductor_query(elapsed, "ok");
                        }
                        Err(error) => {
                            tracing::warn!(
                                %error,
                                %model,
                                "conductor /query returned an unusable body"
                            );
                            crate::metrics::RouterMetrics::record_conductor_query(
                                elapsed, "decode",
                            );
                            other_failure = true;
                        }
                    }
                }
                Err(error) => {
                    let (reason, failure) = match error {
                        TransportError::Timeout => ("timeout", Failure::Unavailable),
                        TransportError::Overloaded => ("overloaded", Failure::Local),
                        TransportError::Unavailable(_) => ("unavailable", Failure::Unavailable),
                        TransportError::Rejected { .. } => ("rejected", Failure::Rejected),
                    };
                    crate::metrics::RouterMetrics::record_conductor_query(elapsed, reason);
                    match failure {
                        Failure::Unavailable => health_failure = true,
                        Failure::Rejected => other_failure = true,
                        Failure::Local => local_failure = true,
                    }
                }
            }
        }
        if tracing::enabled!(tracing::Level::DEBUG) {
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
            tracing::debug!(
                tokens = query.tokens.len(),
                block_size = query.block_size,
                hits = ?visible,
                "conductor /query"
            );
        }
        if any_success {
            Ok(hits)
        } else if health_failure {
            Err(Failure::Unavailable)
        } else if other_failure {
            Err(Failure::Rejected)
        } else if local_failure {
            Err(Failure::Local)
        } else {
            Ok(hits)
        }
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
        f.debug_struct("Runtime").finish()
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
            // measures; keep it short so an unreachable host costs one failed
            // probe rather than a stalled request.
            Duration::from_millis(100),
        )
        .map(Arc::new)?;
        let (placement, provider) = build(transport as Arc<dyn Transport>, config);
        Ok(Self {
            placement,
            provider,
            reconcile_interval,
        })
    }

    /// Register the sources of one worker. Returns per-source failures; the
    /// call is idempotent, so retrying after a partial failure is safe.
    pub fn register_sources(&self, sources: &[SourceRegistration]) -> Vec<String> {
        sources
            .iter()
            .filter_map(|source| self.placement.register(source).err())
            .collect()
    }
}

/// Build the pair the rest of the router needs: the placement itself (for
/// registration) and the policy-facing provider (for queries).
pub fn build(
    transport: Arc<dyn Transport>,
    config: ConductorConfig,
) -> (Arc<ConductorPlacement>, Arc<dyn TieredMatchProvider>) {
    let placement = Arc::new(ConductorPlacement::new(transport, config.clone()));
    // Publish the initial (closed) state so the gauge series exists before the
    // first transition.
    crate::metrics::RouterMetrics::set_conductor_breaker_open(false);
    let breaker = Breaker::new(
        placement.clone(),
        config.breaker,
        "conductor",
        config.evidence_ttl,
    )
    .with_on_state_change(Arc::new(|state| {
        crate::metrics::RouterMetrics::set_conductor_breaker_open(matches!(
            state,
            CircuitState::Open
        ));
    }));
    let provider: Arc<dyn TieredMatchProvider> = Arc::new(ProviderAdapter::new(Arc::new(breaker)));
    (placement, provider)
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
pub(crate) mod test_support {
    use super::*;
    use rmpv::Value;

    pub(crate) fn ok_body() -> Vec<u8> {
        let mut body = Vec::new();
        rmpv::encode::write_value(
            &mut body,
            &Value::Map(vec![(
                Value::from("status"),
                Value::from("registered successfully"),
            )]),
        )
        .expect("encode ok body");
        body
    }

    pub(crate) fn config() -> ConductorConfig {
        ConductorConfig {
            tenant_id: "default".to_string(),
            hash: HashProfile::vllm_v1("0"),
            evidence_ttl: Duration::from_millis(50),
            breaker: BreakerConfig {
                max_failures: 3,
                cooldown: Duration::from_millis(10),
            },
        }
    }

    pub(crate) fn registration() -> SourceRegistration {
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
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::test_support::ok_body as register_ok;
    use super::test_support::{config, registration};
    use super::transport::ScriptedTransport;
    use super::*;
    use crate::kv_index::StorageTier;
    use rmpv::Value;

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

    /// One `/query` answer where `inst-a` holds four device blocks.
    fn hit_body() -> Vec<u8> {
        rmp_body(Value::Map(vec![(
            Value::from("inst-a"),
            Value::Map(vec![(
                Value::from("rank_matches"),
                Value::Map(vec![(Value::from("0"), rank(64, 64, 64, 64))]),
            )]),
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
            Value::Map(vec![(
                Value::from("rank_matches"),
                Value::Map(vec![(Value::from("0"), rank(64, 64, 64, 64))]),
            )]),
        )]));
        let transport = ScriptedTransport::new(vec![Ok(register_ok()), Ok(body)]);
        let (placement, provider) = build(transport, config());
        placement.register(&registration()).unwrap();
        let tokens: Vec<u32> = (0..64).collect();
        assert!(provider.matches(&tokens, 16, None, 0).is_empty());
    }

    /// A failed rank registration must not credit a stale rank hit just because
    /// a sibling rank of the same instance is confirmed.
    #[test]
    fn unconfirmed_rank_hits_are_filtered_out() {
        let body = rmp_body(Value::Map(vec![(
            Value::from("inst-a"),
            Value::Map(vec![(
                Value::from("rank_matches"),
                Value::Map(vec![
                    (Value::from("0"), rank(64, 64, 64, 64)),
                    (Value::from("1"), rank(64, 64, 64, 64)),
                ]),
            )]),
        )]));
        let transport = ScriptedTransport::new(vec![
            Ok(register_ok()),
            Err(TransportError::Unavailable("down".to_string())),
            Ok(body),
        ]);
        let (placement, provider) = build(transport, config());
        placement.register(&registration()).unwrap();
        let mut second = registration();
        second.dp_rank = 1;
        assert!(placement.register(&second).is_err());
        let tokens: Vec<u32> = (0..64).collect();
        let hits = provider.matches(&tokens, 16, None, 0);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].target.dp_rank, 0);
    }

    /// A rank with a pending unregister must not earn credit while a sibling
    /// rank is still desired and confirmed.
    #[test]
    fn pending_unregister_rank_hits_are_filtered_out() {
        let body = rmp_body(Value::Map(vec![(
            Value::from("inst-a"),
            Value::Map(vec![(
                Value::from("rank_matches"),
                Value::Map(vec![
                    (Value::from("0"), rank(64, 64, 64, 64)),
                    (Value::from("1"), rank(64, 64, 64, 64)),
                ]),
            )]),
        )]));
        let transport = ScriptedTransport::new(vec![
            Ok(register_ok()),
            Ok(register_ok()),
            Err(TransportError::Unavailable("down".to_string())),
            Ok(body),
        ]);
        let (placement, provider) = build(transport, config());
        placement.register(&registration()).unwrap();
        let mut second = registration();
        second.dp_rank = 1;
        placement.register(&second).unwrap();
        assert!(placement.unregister("inst-a", 0).is_err());
        let tokens: Vec<u32> = (0..64).collect();
        let hits = provider.matches(&tokens, 16, None, 0);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].target.dp_rank, 1);
    }

    /// A model-scoped query uses the binding's known model instead of probing
    /// every registered context.
    #[test]
    fn model_scoped_query_issues_one_context() {
        let transport = ScriptedTransport::new(vec![
            Ok(register_ok()),
            Ok(register_ok()),
            Ok(hit_body()),
        ]);
        let (placement, _provider) = build(transport.clone(), config());
        placement.register(&registration()).unwrap();
        let mut second = registration();
        second.model = "m2".to_string();
        placement.register(&second).unwrap();
        let tokens: Vec<u32> = (0..64).collect();
        let hits = <ConductorPlacement as BreakerTarget>::call(
            &placement,
            &PlacementQuery {
                tokens: &tokens,
                block_size: 16,
                lora_name: None,
                model: Some("m2"),
            },
        )
        .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(
            transport
                .requests()
                .into_iter()
                .filter(|(path, _)| path == "/query")
                .count(),
            1
        );
    }

    /// A body violating the tier invariants is dropped, and the request still
    /// gets an answer. Another instance's hits stay usable.
    #[test]
    fn a_broken_instance_is_dropped_alone() {
        let body = rmp_body(Value::Map(vec![
            (
                Value::from("inst-a"),
                Value::Map(vec![(
                    Value::from("rank_matches"),
                    Value::Map(vec![(Value::from("0"), rank(128, 64, 64, 64))]),
                )]),
            ),
            (
                Value::from("inst-b"),
                Value::Map(vec![(
                    Value::from("rank_matches"),
                    Value::Map(vec![(Value::from("0"), rank(64, 64, 64, 64))]),
                )]),
            ),
        ]));
        let transport =
            ScriptedTransport::new(vec![Ok(register_ok()), Ok(register_ok()), Ok(body)]);
        let (placement, provider) = build(transport, config());
        placement.register(&registration()).unwrap();
        let mut second = registration();
        second.instance_id = "inst-b".to_string();
        placement.register(&second).unwrap();
        let tokens: Vec<u32> = (0..64).collect();
        let hits = provider.matches(&tokens, 16, None, 0);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].target.instance_id.as_ref(), "inst-b");
    }

    /// a transport failure is a miss, not an error.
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

    /// A query whose block size has no registered context is not sent either.
    #[test]
    fn a_query_for_another_block_size_is_not_sent() {
        let transport = ScriptedTransport::new(vec![Ok(register_ok())]);
        let (placement, provider) = build(transport.clone(), config());
        placement.register(&registration()).unwrap();
        let tokens: Vec<u32> = (0..64).collect();
        assert!(provider.matches(&tokens, 128, None, 0).is_empty());
        assert_eq!(transport.requests().len(), 1, "only the registration");
    }

    /// Contexts are keyed by `(model, block_size)`: two models with the same
    /// block size are both queried, instead of the second inheriting the first
    /// model's name.
    #[test]
    fn contexts_are_keyed_by_model_and_block_size() {
        let empty = rmp_body(Value::Map(vec![]));
        let transport = ScriptedTransport::new(vec![
            Ok(register_ok()),
            Ok(register_ok()),
            Ok(empty.clone()),
            Ok(empty),
        ]);
        let (placement, provider) = build(transport.clone(), config());
        placement.register(&registration()).unwrap();
        let mut second = registration();
        second.instance_id = "inst-b".to_string();
        second.model = "m2".to_string();
        placement.register(&second).unwrap();
        let tokens: Vec<u32> = (0..64).collect();
        assert!(provider.matches(&tokens, 16, None, 0).is_empty());
        let queries = transport
            .requests()
            .into_iter()
            .filter(|(path, _)| path == "/query")
            .count();
        assert_eq!(queries, 2, "one query per registered model");
    }

    /// unregistering an instance removes every rank it holds.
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

    /// Removing a source that never landed must not call Conductor: there is
    /// nothing there to forget, and a 4xx would make the removal fail forever.
    #[test]
    fn unregistering_an_unknown_instance_sends_nothing() {
        let transport = ScriptedTransport::new(vec![]);
        let (placement, _provider) = build(transport.clone(), config());
        assert!(placement.unregister_instance("inst-a").is_empty());
        assert!(transport.requests().is_empty());
    }

    /// A lost register response may still have installed the source; removal
    /// must therefore send /unregister instead of dropping the intent locally.
    #[test]
    fn a_timed_out_registration_still_unregisters_on_removal() {
        let transport = ScriptedTransport::new(vec![Err(TransportError::Timeout), Ok(Vec::new())]);
        let (placement, _provider) = build(transport.clone(), config());
        assert!(placement.register(&registration()).is_err());
        assert!(placement.unregister_instance("inst-a").is_empty());
        let paths: Vec<String> = transport
            .requests()
            .into_iter()
            .map(|(path, _)| path)
            .collect();
        assert_eq!(paths, vec!["/register", "/unregister"]);
        assert!(placement.registered().is_empty());
    }

    /// A changed rank set must retract ranks no longer desired.
    #[test]
    fn unregister_ranks_except_removes_only_the_dropped_ranks() {
        let transport =
            ScriptedTransport::new(vec![Ok(register_ok()), Ok(register_ok()), Ok(Vec::new())]);
        let (placement, _provider) = build(transport.clone(), config());
        let mut first = registration();
        first.dp_rank = 0;
        placement.register(&first).unwrap();
        let mut second = registration();
        second.dp_rank = 1;
        placement.register(&second).unwrap();
        let keep = HashSet::from([0]);
        assert!(placement
            .unregister_ranks_except("inst-a", &keep)
            .is_empty());
        assert_eq!(
            placement.registered(),
            HashSet::from([("inst-a".to_string(), 0)])
        );
        assert_eq!(
            transport
                .requests()
                .into_iter()
                .filter(|(path, _)| path == "/unregister")
                .count(),
            1
        );
    }

    /// reconciliation re-registers a source Conductor forgot (a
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

    /// Another tenant's entry for the same instance and rank must not make a
    /// local missing registration look live.
    #[test]
    fn reconciliation_ignores_other_tenants_services() {
        let services = map_body(vec![
            ("count", Value::from(1)),
            (
                "services",
                Value::Array(vec![Value::Map(vec![
                    (Value::from("InstanceID"), Value::from("inst-a")),
                    (Value::from("DPRank"), Value::from(0)),
                    (Value::from("TenantID"), Value::from("other")),
                ])]),
            ),
        ]);
        let transport =
            ScriptedTransport::new(vec![Ok(register_ok()), Ok(services), Ok(register_ok())]);
        let (placement, _provider) = build(transport.clone(), config());
        placement.register(&registration()).unwrap();
        assert_eq!(placement.reconcile().unwrap(), 1);
        assert_eq!(
            transport
                .requests()
                .into_iter()
                .filter(|(path, _)| path == "/register")
                .count(),
            2
        );
    }

    /// A missing TenantID is not a wildcard: an unqualified entry cannot make a
    /// local registration look live.
    #[test]
    fn reconciliation_does_not_trust_missing_tenant() {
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
        let transport =
            ScriptedTransport::new(vec![Ok(register_ok()), Ok(services), Ok(register_ok())]);
        let (placement, _provider) = build(transport.clone(), config());
        placement.register(&registration()).unwrap();
        assert_eq!(placement.reconcile().unwrap(), 1);
    }

    /// The same instance/rank under another tenant does not hide the configured
    /// tenant's live entry.
    #[test]
    fn reconciliation_matches_only_the_configured_tenant() {
        let services = map_body(vec![
            ("count", Value::from(2)),
            (
                "services",
                Value::Array(vec![
                    Value::Map(vec![
                        (Value::from("InstanceID"), Value::from("inst-a")),
                        (Value::from("DPRank"), Value::from(0)),
                        (Value::from("TenantID"), Value::from("other")),
                    ]),
                    Value::Map(vec![
                        (Value::from("InstanceID"), Value::from("inst-a")),
                        (Value::from("DPRank"), Value::from(0)),
                        (Value::from("TenantID"), Value::from("default")),
                    ]),
                ]),
            ),
        ]);
        let transport = ScriptedTransport::new(vec![Ok(register_ok()), Ok(services)]);
        let (placement, _provider) = build(transport.clone(), config());
        placement.register(&registration()).unwrap();
        assert_eq!(placement.reconcile().unwrap(), 0);
        assert_eq!(transport.requests().len(), 2);
    }

    /// A re-added worker clears pending removal when its intent is recorded, so
    /// a failed re-registration does not later unregister the live worker.
    #[test]
    fn re_register_clears_pending_removal() {
        let services = map_body(vec![
            ("count", Value::from(1)),
            (
                "services",
                Value::Array(vec![Value::Map(vec![
                    (Value::from("InstanceID"), Value::from("inst-a")),
                    (Value::from("DPRank"), Value::from(0)),
                    (Value::from("TenantID"), Value::from("default")),
                ])]),
            ),
        ]);
        let transport = ScriptedTransport::new(vec![
            Ok(register_ok()),
            Err(TransportError::Unavailable("down".to_string())),
            Err(TransportError::Unavailable("down".to_string())),
            Ok(services),
        ]);
        let (placement, _provider) = build(transport.clone(), config());
        placement.register(&registration()).unwrap();
        assert!(placement.unregister("inst-a", 0).is_err());
        assert!(placement.register(&registration()).is_err());
        assert_eq!(placement.reconcile().unwrap(), 0);
        assert_eq!(
            transport
                .requests()
                .into_iter()
                .filter(|(path, _)| path == "/unregister")
                .count(),
            1
        );
    }

    /// A failed registration must be retried even if Conductor still lists the
    /// key from an older registration with a different descriptor.
    #[test]
    fn reconciliation_retries_a_failed_registration_even_when_key_is_live() {
        let services = map_body(vec![
            ("count", Value::from(1)),
            (
                "services",
                Value::Array(vec![Value::Map(vec![
                    (Value::from("InstanceID"), Value::from("inst-a")),
                    (Value::from("DPRank"), Value::from(0)),
                    (Value::from("TenantID"), Value::from("default")),
                ])]),
            ),
        ]);
        let transport = ScriptedTransport::new(vec![
            Err(TransportError::Unavailable("down".to_string())),
            Ok(services),
            Ok(register_ok()),
        ]);
        let (placement, _provider) = build(transport.clone(), config());
        assert!(placement.register(&registration()).is_err());
        assert_eq!(placement.reconcile().unwrap(), 1);
        assert_eq!(placement.registered().len(), 1);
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
                    (Value::from("TenantID"), Value::from("default")),
                ])]),
            ),
        ]);
        let transport = ScriptedTransport::new(vec![Ok(register_ok()), Ok(services)]);
        let (placement, _provider) = build(transport.clone(), config());
        placement.register(&registration()).unwrap();
        assert_eq!(placement.reconcile().unwrap(), 0);
        assert_eq!(transport.requests().len(), 2);
    }

    /// A registration that failed at startup is still retried by reconciliation.
    #[test]
    fn reconciliation_retries_a_registration_that_failed() {
        let services_empty = map_body(vec![
            ("count", Value::from(0)),
            ("services", Value::Array(Vec::new())),
        ]);
        let transport = ScriptedTransport::new(vec![
            Err(TransportError::Unavailable("down".to_string())),
            Ok(services_empty),
            Ok(register_ok()),
        ]);
        let (placement, _provider) = build(transport.clone(), config());
        assert!(placement.register(&registration()).is_err());
        assert_eq!(placement.reconcile().unwrap(), 1);
        assert_eq!(placement.registered().len(), 1);
    }

    /// A failed unregister stays pending and is retried by reconciliation.
    /// Conductor answers 404 for a source it no longer knows; the removal is
    /// complete and must not stay in `pending_removal` forever.
    #[test]
    fn unregistering_a_source_conductor_does_not_know_is_a_completed_removal() {
        let transport = ScriptedTransport::new(vec![
            Ok(register_ok()),
            Err(TransportError::Rejected {
                status: 404,
                body: "service not found".to_string(),
            }),
        ]);
        let (placement, _provider) = build(transport.clone(), config());
        placement.register(&registration()).unwrap();
        placement.unregister("inst-a", 0).unwrap();
        assert!(placement.registered().is_empty());
        {
            let registrations = placement.registrations.lock();
            assert!(registrations.pending_removal.is_empty());
            assert!(!registrations.attempted.contains(&("inst-a".to_string(), 0)));
        }
        // Reconciliation must not issue another /unregister for it.
        let transport = ScriptedTransport::new(vec![Ok(map_body(vec![
            ("count", Value::from(0)),
            ("services", Value::Array(vec![])),
        ]))]);
        let (placement, _provider) = build(transport.clone(), config());
        placement.unregister("inst-a", 0).unwrap();
        assert!(transport.requests().is_empty());
    }

    #[test]
    fn reconciliation_retries_a_failed_unregister() {
        let services = map_body(vec![
            ("count", Value::from(1)),
            (
                "services",
                Value::Array(vec![Value::Map(vec![
                    (Value::from("InstanceID"), Value::from("inst-a")),
                    (Value::from("DPRank"), Value::from(0)),
                    (Value::from("TenantID"), Value::from("default")),
                ])]),
            ),
        ]);
        let transport = ScriptedTransport::new(vec![
            Ok(register_ok()),
            Err(TransportError::Unavailable("down".to_string())),
            Ok(services),
            Ok(Vec::new()),
        ]);
        let (placement, _provider) = build(transport.clone(), config());
        placement.register(&registration()).unwrap();
        assert!(placement.unregister("inst-a", 0).is_err());
        assert_eq!(placement.reconcile().unwrap(), 0);
        assert!(placement.registered().is_empty());
        let paths: Vec<String> = transport
            .requests()
            .into_iter()
            .map(|(path, _)| path)
            .collect();
        assert_eq!(
            paths,
            vec![
                "/register".to_string(),
                "/unregister".to_string(),
                "/services".to_string(),
                "/unregister".to_string()
            ]
        );
    }

    #[test]
    fn metrics_record_queries_registration_and_breaker_state() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            let transport = ScriptedTransport::new(vec![Ok(register_ok()), Ok(hit_body())]);
            let (placement, provider) = build(transport, config());
            placement.register(&registration()).expect("register");
            let tokens: Vec<u32> = (0..64).collect();
            assert!(!provider.matches(&tokens, 16, None, 0).is_empty());
        });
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
        let tokens: Vec<u32> = (0..64).collect();
        metrics::with_local_recorder(&recorder, || {
            // No registration yet: the query must not reach the transport.
            let transport = ScriptedTransport::new(Vec::new());
            let (_placement, provider) = build(transport, config());
            assert!(provider.matches(&tokens, 16, None, 0).is_empty());

            // Registered, but the answer cannot be decoded.
            let transport = ScriptedTransport::new(vec![Ok(register_ok()), Ok(vec![0xc1])]);
            let (placement, provider) = build(transport, config());
            placement.register(&registration()).expect("register");
            assert!(provider.matches(&tokens, 16, None, 0).is_empty());
        });
        let rendered = handle.render();
        assert!(
            rendered
                .contains(r#"vllm_router_conductor_query_skipped_total{reason="no_context"} 1"#),
            "{rendered}"
        );
        assert!(
            rendered.contains(r#"vllm_router_conductor_query_errors_total{reason="decode"} 1"#),
            "{rendered}"
        );
    }
}
