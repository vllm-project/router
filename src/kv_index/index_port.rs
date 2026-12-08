//! The port an external placement index plugs into.
//!
//! Everything a backend-neutral placement index needs in order to be driven by
//! the router lives here: the request-independent description of a registered
//! worker, and the lifecycle operations the router performs on it. Nothing in
//! this module knows how the index is reached, what wire format it speaks, or
//! where it stores its answers.
//!
//! A backend implements [`ExternalPlacementIndex`] and hands back a
//! [`TieredMatchProvider`](crate::kv_index::routing_provider::TieredMatchProvider)
//! from [`ExternalPlacementIndex::provider`]. The policy reads placement through
//! that provider only, so an index can serve both colocated and
//! prefill/decode-separated pools without the policy knowing which is which.
//!
//! # Scope
//!
//! * **Colocated** — one engine owns both roles; it registers once.
//! * **Prefill/decode separated** — each engine registers on its own behalf. A
//!   Decode engine additionally reports where it can replay KV events
//!   ([`SourceRegistration::replay_endpoint`]), because it consumes rather than
//!   produces them.
//!
//! Both shapes reach the index through the same [`SourceRegistration`], so the
//! difference lives in how many registrations a pool makes, not in the port.

use std::sync::Arc;
use std::time::Duration;

use super::routing_provider::TieredMatchProvider;
use super::source::discovery::WorkerKvInfo;
use super::RoutableTarget;

/// Who publishes the KV events this registration covers.
///
/// The router only forwards this identity; it does not interpret the events.
/// The wire spelling is a property of the backend and stays there.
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
/// before the engine has been probed. A backend registers it and, from then on,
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

/// Lifecycle operations the router performs on an external placement index.
///
/// The index owns residency; the router only tells it which engines exist and
/// asks it where prefixes are. Implementations must treat every method as
/// callable from any thread and must not block indefinitely: a slow index
/// degrades placement, never the request path.
pub trait ExternalPlacementIndex: Send + Sync {
    /// Read-only placement port the policy consumes.
    fn provider(&self) -> Arc<dyn TieredMatchProvider>;

    /// Register one engine. Returns the per-endpoint failures; an empty vector
    /// means every event source was accepted.
    ///
    /// Re-registering the same `(instance_id, dp_rank)` with the same endpoints
    /// is idempotent, so a retry after a partial failure is safe.
    fn register_worker(
        &self,
        info: &WorkerKvInfo,
        endpoints: &[String],
        replay_endpoints: Option<&[String]>,
    ) -> Vec<String>;

    /// Drop one rank of an engine.
    fn unregister(&self, instance_id: &str, dp_rank: u32) -> Result<(), String>;

    /// Drop every rank of an engine, returning the instance ids left behind for
    /// the caller to retire.
    fn unregister_instance(&self, instance_id: &str) -> Vec<String>;

    /// Re-register anything the index has forgotten. Returns how many sources
    /// were re-sent. An index that has no lease concept still needs this after
    /// a restart, when the router's view is correct and the index's is empty.
    fn reconcile(&self) -> Result<usize, String>;

    /// `(instance_id, dp_rank)` pairs the index currently knows.
    fn registered(&self) -> std::collections::HashSet<(String, u32)>;

    /// How often the router should call [`Self::reconcile`].
    fn reconcile_interval(&self) -> Duration;

    /// Targets the index can currently answer about, in registration order.
    ///
    /// The policy uses this to decide whether a candidate is priceable at all;
    /// an empty vector means "ask [`Self::provider`] per request instead".
    fn known_targets(&self) -> Vec<RoutableTarget> {
        Vec::new()
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::kv_index::routing_provider::{RequestHashCache, TieredMatchProvider};
    use crate::kv_index::TierMatch;
    use std::collections::HashSet;
    use std::sync::Mutex;

    /// The port has to be implementable without any wire format, otherwise it
    /// is not a port. This backend stores registrations in a map and answers
    /// every query with one device-tier block.
    #[derive(Default)]
    struct InMemoryIndex {
        registered: Mutex<HashSet<(String, u32)>>,
    }

    #[derive(Debug)]
    struct OneBlockProvider;

    impl TieredMatchProvider for OneBlockProvider {
        fn matches(
            &self,
            _tokens: &[u32],
            _block_size: u32,
            _lora_name: Option<&str>,
            _dp_rank: u32,
        ) -> Vec<TierMatch> {
            Vec::new()
        }

        fn matches_with_cache<'a>(
            &self,
            _tokens: &'a [u32],
            _block_size: u32,
            _lora_name: Option<&str>,
            _dp_rank: u32,
            _cache: &mut RequestHashCache<'a>,
        ) -> Vec<TierMatch> {
            Vec::new()
        }
    }

    impl ExternalPlacementIndex for InMemoryIndex {
        fn provider(&self) -> Arc<dyn TieredMatchProvider> {
            Arc::new(OneBlockProvider)
        }

        fn register_worker(
            &self,
            info: &WorkerKvInfo,
            endpoints: &[String],
            _replay_endpoints: Option<&[String]>,
        ) -> Vec<String> {
            if endpoints.is_empty() {
                return vec!["no endpoints".to_string()];
            }
            for rank in &info.ranks {
                self.registered
                    .lock()
                    .unwrap()
                    .insert((info.instance_id.clone(), *rank));
            }
            Vec::new()
        }

        fn unregister(&self, instance_id: &str, dp_rank: u32) -> Result<(), String> {
            self.registered
                .lock()
                .unwrap()
                .remove(&(instance_id.to_string(), dp_rank));
            Ok(())
        }

        fn unregister_instance(&self, instance_id: &str) -> Vec<String> {
            let mut registered = self.registered.lock().unwrap();
            registered.retain(|(instance, _)| instance != instance_id);
            vec![instance_id.to_string()]
        }

        fn reconcile(&self) -> Result<usize, String> {
            Ok(self.registered.lock().unwrap().len())
        }

        fn registered(&self) -> HashSet<(String, u32)> {
            self.registered.lock().unwrap().clone()
        }

        fn reconcile_interval(&self) -> Duration {
            Duration::from_secs(30)
        }
    }

    fn registration() -> SourceRegistration {
        SourceRegistration {
            instance_id: "http://127.0.0.1:9900".to_string(),
            model: "m".to_string(),
            block_size: 16,
            dp_rank: 0,
            endpoint: "tcp://127.0.0.1:5565".to_string(),
            replay_endpoint: Some("tcp://127.0.0.1:5581".to_string()),
            publisher: PublisherKind::Vllm,
        }
    }

    #[test]
    fn a_registration_describes_a_producer_and_a_consumer() {
        let producer = SourceRegistration {
            replay_endpoint: None,
            ..registration()
        };
        let consumer = registration();
        // The only difference between the two halves of a separated pool is
        // whether replay is declared, so the port carries it as an option
        // instead of a second registration type.
        assert!(producer.replay_endpoint.is_none());
        assert!(consumer.replay_endpoint.is_some());
        assert_eq!(producer.instance_id, consumer.instance_id);
    }

    #[test]
    fn registration_is_idempotent_per_rank() {
        let index = InMemoryIndex::default();
        let info = WorkerKvInfo {
            instance_id: "http://127.0.0.1:9900".to_string(),
            block_size: Some(16),
            ranks: vec![0],
            cache_key: None,
        };
        let endpoints = vec!["tcp://127.0.0.1:5565".to_string()];
        assert!(index.register_worker(&info, &endpoints, None).is_empty());
        assert!(index.register_worker(&info, &endpoints, None).is_empty());
        assert_eq!(index.registered().len(), 1);
    }

    #[test]
    fn an_empty_endpoint_set_is_a_failure_not_a_registration() {
        let index = InMemoryIndex::default();
        let info = WorkerKvInfo {
            instance_id: "http://127.0.0.1:9900".to_string(),
            block_size: Some(16),
            ranks: vec![0],
            cache_key: None,
        };
        assert_eq!(
            index.register_worker(&info, &[], None),
            vec!["no endpoints".to_string()]
        );
        assert!(index.registered().is_empty());
    }

    #[test]
    fn unregistering_an_instance_leaves_other_instances_alone() {
        let index = InMemoryIndex::default();
        let info = |id: &str| WorkerKvInfo {
            instance_id: id.to_string(),
            block_size: Some(16),
            ranks: vec![0],
            cache_key: None,
        };
        let endpoints = vec!["tcp://127.0.0.1:5565".to_string()];
        for id in ["a", "b"] {
            assert!(index
                .register_worker(&info(id), &endpoints, None)
                .is_empty());
        }
        assert_eq!(index.unregister_instance("a"), vec!["a".to_string()]);
        assert_eq!(
            index.registered(),
            HashSet::from([("b".to_string(), 0u32)])
        );
    }
}
