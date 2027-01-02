//! Consistent hashing load balancing policy
//!
//! This policy implements consistent hashing to route requests to workers based on
//! session ID or user ID, ensuring that requests from the same user/session are
//! consistently routed to the same worker for better cache locality.

use std::collections::{BTreeMap, HashSet};
use std::sync::{Arc, RwLock};

use tracing::debug;
use tracing::info;

use super::get_healthy_worker_indices;
use super::LoadBalancingPolicy;
use super::RequestHeaders;
use crate::core::Worker;
use crate::routing_key;

/// Number of virtual nodes per physical worker (for better load distribution)
pub const VIRTUAL_NODES_PER_WORKER: u32 = 160;

/// Consistent hashing policy
///
/// Routes requests based on session ID or user ID using consistent hashing,
/// ensuring that requests from the same user/session consistently go to the same worker.
#[derive(Debug)]
pub struct ConsistentHashPolicy {
    /// Number of virtual nodes per physical worker
    virtual_nodes: u32,
    /// Hash ring mapping hash values to worker URLs
    hash_ring: RwLock<BTreeMap<u64, String>>,
    /// Current set of workers (for detecting changes)
    current_workers: RwLock<Vec<String>>,
}

impl ConsistentHashPolicy {
    pub fn new() -> Self {
        Self::with_virtual_nodes(VIRTUAL_NODES_PER_WORKER)
    }

    /// Create a consistent hashing policy with a custom number of virtual nodes.
    ///
    /// `0` is the historical unvalidated default: factory/registry callers
    /// that skip `RouterConfig::validate` used to ignore the field and get 160.
    pub fn with_virtual_nodes(virtual_nodes: u32) -> Self {
        Self {
            virtual_nodes: if virtual_nodes == 0 {
                VIRTUAL_NODES_PER_WORKER
            } else {
                virtual_nodes
            },
            hash_ring: RwLock::new(BTreeMap::new()),
            current_workers: RwLock::new(Vec::new()),
        }
    }

    /// Hash a routing key using the same function as request key extraction.
    pub fn fbi_hash(key: &str) -> u64 {
        routing_key::fbi_hash(key)
    }

    /// Update the hash ring when workers change
    fn update_hash_ring(&self, workers: &[Arc<dyn Worker>]) {
        let worker_urls: Vec<String> = workers.iter().map(|w| w.url().to_string()).collect();

        // Check if workers have changed
        {
            let current = self.current_workers.read().unwrap();
            if *current == worker_urls {
                return; // No change needed
            }
            // The lookup skips workers that are not in the list, which gives the
            // same result as a ring without them. A retry that leaves out a full
            // worker must not rebuild the ring for everyone.
            let known: HashSet<&str> = current.iter().map(String::as_str).collect();
            if worker_urls.iter().all(|url| known.contains(url.as_str())) {
                return;
            }
        }

        // Rebuild hash ring
        let mut new_ring = BTreeMap::new();

        for worker_url in &worker_urls {
            // Create virtual nodes for better distribution
            for i in 0..self.virtual_nodes {
                let virtual_key = format!("{}:{}", worker_url, i);
                let hash_value = Self::fbi_hash(&virtual_key);
                new_ring.insert(hash_value, worker_url.clone());
            }
        }

        // Update both the ring and current workers
        {
            let mut ring = self.hash_ring.write().unwrap();
            *ring = new_ring;
        }
        {
            let mut current = self.current_workers.write().unwrap();
            *current = worker_urls;
        }

        info!(
            "Updated consistent hash ring with {} workers and {} virtual nodes",
            workers.len(),
            workers.len() as u64 * u64::from(self.virtual_nodes)
        );
    }

    /// Find the worker for a given hash key using consistent hashing
    fn find_worker_by_hash(&self, hash_key: &str, workers: &[Arc<dyn Worker>]) -> Option<String> {
        let hash_value = Self::fbi_hash(hash_key);

        let ring = self.hash_ring.read().unwrap();
        if ring.is_empty() {
            return None;
        }

        // Find the first of these workers with hash >= our hash value
        // If none found, wrap around to the smallest hash
        let selected_worker = ring
            .range(hash_value..)
            .chain(ring.range(..hash_value))
            .find(|(_, url)| workers.iter().any(|worker| worker.url() == url.as_str()))
            .map(|(_, worker_url)| worker_url.clone());

        if let Some(ref worker) = selected_worker {
            debug!(
                "Consistent hash: key='{}' hash={:016x} -> worker='{}'",
                hash_key, hash_value, worker
            );
        }

        selected_worker
    }

    /// Handle DP-aware routing by extracting DP rank from worker URL
    fn extract_dp_info(&self, worker_url: &str) -> (String, Option<usize>) {
        if worker_url.contains('@') {
            let parts: Vec<&str> = worker_url.split('@').collect();
            if parts.len() == 2 {
                if let Ok(dp_rank) = parts[1].parse::<usize>() {
                    return (parts[0].to_string(), Some(dp_rank));
                }
            }
        }
        (worker_url.to_string(), None)
    }
}

impl LoadBalancingPolicy for ConsistentHashPolicy {
    fn select_worker_with_headers(
        &self,
        workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
        headers: Option<&RequestHeaders>,
    ) -> Option<usize> {
        let healthy_indices = get_healthy_worker_indices(workers);

        if healthy_indices.is_empty() {
            return None;
        }

        // Update hash ring if needed
        self.update_hash_ring(workers);

        // Extract hash key with priority: headers > body > fallback
        let hash_key = routing_key::extract_hash_key(request_text, headers);

        // DEBUG: Log the request text and extracted hash key
        if let Some(text) = request_text {
            debug!("CONSISTENT_HASH_DEBUG: Request text length: {}", text.len());
        }
        if let Some(hdrs) = headers {
            debug!(
                "CONSISTENT_HASH_DEBUG: Headers available: {:?}",
                hdrs.keys().collect::<Vec<_>>()
            );
        }
        info!("CONSISTENT_HASH_DEBUG: Extracted hash key: {}", hash_key);

        // Find target worker using consistent hashing
        let target_worker_url = match self.find_worker_by_hash(&hash_key, workers) {
            Some(url) => {
                info!(
                    "CONSISTENT_HASH_DEBUG: Hash key '{}' mapped to worker: {}",
                    hash_key, url
                );
                url
            }
            None => {
                // Fallback to first healthy worker if hash ring is empty
                let fallback_idx = healthy_indices[0];
                let worker_url = workers[fallback_idx].url();
                info!(
                    "CONSISTENT_HASH_DEBUG: Hash ring empty, falling back to worker: {}",
                    worker_url
                );
                workers[fallback_idx].record_processed_policy_decision(self.name());
                return Some(fallback_idx);
            }
        };

        // Handle DP-aware routing - extract base URL if needed
        let (base_url, dp_rank) = self.extract_dp_info(&target_worker_url);

        // Find the worker index that matches our target
        let selected_idx = if let Some(_dp_rank) = dp_rank {
            // For DP-aware routing, find exact match including DP rank
            workers.iter().position(|w| w.url() == target_worker_url)
        } else {
            // For regular routing, find by base URL
            workers.iter().position(|w| {
                let (worker_base_url, _) = self.extract_dp_info(w.url());
                worker_base_url == base_url
            })
        };

        debug!(
            "CONSISTENT_HASH_DEBUG: Target worker URL: {}, DP rank: {:?}",
            target_worker_url, dp_rank
        );

        match selected_idx {
            Some(idx) => {
                // Verify the worker is healthy
                if workers[idx].is_available() {
                    let worker_url = workers[idx].url();
                    debug!(
                        "CONSISTENT_HASH_DEBUG: Selected worker at index {}: {}",
                        idx, worker_url
                    );
                    info!(
                        "Consistent hash routing: key='{}' -> worker='{}' (index={})",
                        hash_key, worker_url, idx
                    );

                    // Increment processed counter
                    workers[idx].increment_processed();
                    workers[idx].record_processed_policy_decision(self.name());

                    Some(idx)
                } else {
                    // Target worker is unhealthy, fall back to first healthy worker
                    debug!(
                        "Target worker '{}' is unhealthy, falling back to healthy worker",
                        workers[idx].url()
                    );
                    let fallback_idx = healthy_indices[0];

                    workers[fallback_idx].increment_processed();
                    workers[fallback_idx].record_processed_policy_decision(self.name());

                    Some(fallback_idx)
                }
            }
            None => {
                // Worker not found in current set, fall back to first healthy worker
                debug!(
                    "Target worker '{}' not found in current worker set, falling back",
                    target_worker_url
                );
                let fallback_idx = healthy_indices[0];

                workers[fallback_idx].increment_processed();
                workers[fallback_idx].record_processed_policy_decision(self.name());

                Some(fallback_idx)
            }
        }
    }

    fn name(&self) -> &'static str {
        "consistent_hash"
    }

    fn needs_request_text(&self) -> bool {
        true // We need request text to extract session_id/user_id as fallback
    }

    fn needs_headers(&self) -> bool {
        true // We prefer HTTP headers for routing (x-session-id, etc.)
    }

    fn reset(&self) {
        // Clear the hash ring and force rebuild on next request
        {
            let mut ring = self.hash_ring.write().unwrap();
            ring.clear();
        }
        {
            let mut current = self.current_workers.write().unwrap();
            current.clear();
        }
        info!("Consistent hash policy reset - hash ring cleared");
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn select_worker_pair_with_headers(
        &self,
        prefill_workers: &[Arc<dyn Worker>],
        decode_workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
        headers: Option<&RequestHeaders>,
    ) -> Option<(usize, usize)> {
        // For PD mode, use consistent hashing for both prefill and decode
        // This ensures that the same user's prefill and decode requests
        // go to workers that can share state efficiently

        let prefill_idx =
            self.select_worker_with_headers(prefill_workers, request_text, headers)?;
        let decode_idx = self.select_worker_with_headers(decode_workers, request_text, headers)?;

        Some((prefill_idx, decode_idx))
    }
}

impl Default for ConsistentHashPolicy {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::BasicWorker;
    use crate::core::WorkerType;

    #[test]
    fn routing_hash_keeps_existing_ring_positions() {
        // Pre-refactor ring positions for every key length modulo 8.
        for (key, expected) in [
            ("", 0xc0663e029346e424),
            ("a", 0x29d1ab12ec5fea11),
            ("ab", 0xa9478af8a98672d4),
            ("abc", 0xca00380dc6cd9f55),
            ("abcd", 0xdabaa22c1859697e),
            ("session:12345", 0x21811f150605844f),
            ("abcdef", 0xc98054ddd67f897c),
            ("abcdefg", 0x961b0e4653421dc4),
            (&"x".repeat(101), 0x1a5a6effcaa42585),
        ] {
            assert_eq!(ConsistentHashPolicy::fbi_hash(key), expected, "key {key:?}");
        }
    }

    #[test]
    fn test_fbi_hash_consistency() {
        let key = "test_session_123";
        let hash1 = ConsistentHashPolicy::fbi_hash(key);
        let hash2 = ConsistentHashPolicy::fbi_hash(key);
        assert_eq!(hash1, hash2, "Hash function should be deterministic");
    }

    #[test]
    fn test_consistent_hash_selection() {
        let policy = ConsistentHashPolicy::new();
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new(
                "http://worker1:8000".to_string(),
                WorkerType::Regular,
            )),
            Arc::new(BasicWorker::new(
                "http://worker2:8000".to_string(),
                WorkerType::Regular,
            )),
            Arc::new(BasicWorker::new(
                "http://worker3:8000".to_string(),
                WorkerType::Regular,
            )),
        ];

        // Same session should always go to same worker
        let request = r#"{"session_id": "consistent_test"}"#;
        let idx1 = policy.select_worker(&workers, Some(request));
        let idx2 = policy.select_worker(&workers, Some(request));
        let idx3 = policy.select_worker(&workers, Some(request));

        assert_eq!(idx1, idx2);
        assert_eq!(idx2, idx3);
        assert!(idx1.is_some());
    }

    #[test]
    fn test_consistent_hash_distinct_sessions_cover_workers() {
        let policy = ConsistentHashPolicy::new();
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new(
                "http://worker1:8000".to_string(),
                WorkerType::Regular,
            )),
            Arc::new(BasicWorker::new(
                "http://worker2:8000".to_string(),
                WorkerType::Regular,
            )),
            Arc::new(BasicWorker::new(
                "http://worker3:8000".to_string(),
                WorkerType::Regular,
            )),
        ];

        // The ring depends on worker URLs, so probe distinct session ids until
        // every worker is chosen. A later turn with a different prompt must stay.
        let mut placed = std::collections::HashMap::new();
        for session in 0..64 {
            let request = format!(r#"{{"session_params": {{"session_id": "session-{session}"}}}}"#);
            let idx = policy
                .select_worker(&workers, Some(&request))
                .expect("healthy workers");
            placed.insert(session, idx);
            if placed
                .values()
                .collect::<std::collections::HashSet<_>>()
                .len()
                == workers.len()
            {
                break;
            }
        }
        let covered: std::collections::HashSet<_> = placed.values().copied().collect();
        assert_eq!(
            covered.len(),
            workers.len(),
            "distinct sessions did not cover every worker: {placed:?}"
        );

        let mut representative = std::collections::HashMap::new();
        for (session, idx) in &placed {
            representative.entry(*idx).or_insert(*session);
        }
        for (idx, session) in representative {
            let request = format!(
                r#"{{"prompt": "turn 1", "session_params": {{"session_id": "session-{session}"}}}}"#
            );
            assert_eq!(policy.select_worker(&workers, Some(&request)), Some(idx));
        }
    }

    fn three_workers() -> Vec<Arc<dyn Worker>> {
        ["http://a:8000", "http://b:8000", "http://c:8000"]
            .into_iter()
            .map(|url| {
                Arc::new(BasicWorker::new(url.to_string(), WorkerType::Regular)) as Arc<dyn Worker>
            })
            .collect()
    }

    #[test]
    fn a_shorter_worker_list_keeps_the_ring_and_moves_only_its_sessions() {
        let workers: Vec<Arc<dyn Worker>> = (0..4)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://w{i}:8000"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();
        let pick = |policy: &ConsistentHashPolicy, workers: &[Arc<dyn Worker>], key: usize| {
            let index = policy.select_worker(workers, Some(&format!("session {key}")));
            workers[index.unwrap()].url().to_string()
        };
        let policy = ConsistentHashPolicy::new();
        let before: Vec<_> = (0..200).map(|key| pick(&policy, &workers, key)).collect();
        let fresh = ConsistentHashPolicy::new();
        for (key, before) in before.iter().enumerate() {
            let after = pick(&policy, &workers[1..], key);
            // The same choice as with a ring of the shorter list.
            assert_eq!(after, pick(&fresh, &workers[1..], key));
            assert!(after == *before || before == workers[0].url());
        }
        assert_eq!(policy.current_workers.read().unwrap().len(), 4);
    }

    #[test]
    fn configured_virtual_nodes_change_the_ring() {
        let workers = three_workers();
        let request = r#"{"session_id":"0"}"#;
        let one = ConsistentHashPolicy::with_virtual_nodes(1);
        let many = ConsistentHashPolicy::with_virtual_nodes(VIRTUAL_NODES_PER_WORKER);
        let from_factory = crate::policies::PolicyFactory::create_from_config(
            &crate::config::PolicyConfig::ConsistentHash { virtual_nodes: 1 },
            None,
        );
        let from_registry =
            crate::policies::PolicyRegistry::new(crate::config::PolicyConfig::ConsistentHash {
                virtual_nodes: 1,
            })
            .get_default_policy();

        let one_idx = one
            .select_worker(&workers, Some(request))
            .expect("one-node ring");
        let many_idx = many
            .select_worker(&workers, Some(request))
            .expect("160-node ring");
        let default_idx = ConsistentHashPolicy::new()
            .select_worker(&workers, Some(request))
            .expect("default constructor");
        assert_eq!(workers[one_idx].url(), "http://b:8000");
        assert_eq!(workers[many_idx].url(), "http://c:8000");
        assert_eq!(many_idx, default_idx);
        assert_eq!(
            from_factory.select_worker(&workers, Some(request)),
            Some(one_idx)
        );
        assert_eq!(
            from_registry.select_worker(&workers, Some(request)),
            Some(one_idx)
        );
    }

    #[test]
    fn zero_virtual_nodes_keep_the_default_ring() {
        let workers = three_workers();
        let request = r#"{"session_id":"0"}"#;
        let default_idx = ConsistentHashPolicy::new()
            .select_worker(&workers, Some(request))
            .expect("default constructor");
        assert_eq!(
            ConsistentHashPolicy::with_virtual_nodes(0).select_worker(&workers, Some(request)),
            Some(default_idx)
        );
        assert_eq!(
            crate::policies::PolicyFactory::create_from_config(
                &crate::config::PolicyConfig::ConsistentHash { virtual_nodes: 0 },
                None,
            )
            .select_worker(&workers, Some(request)),
            Some(default_idx)
        );
        assert_eq!(
            crate::policies::PolicyRegistry::new(crate::config::PolicyConfig::ConsistentHash {
                virtual_nodes: 0,
            })
            .get_default_policy()
            .select_worker(&workers, Some(request)),
            Some(default_idx)
        );
        assert_eq!(workers[default_idx].url(), "http://c:8000");
    }
}
