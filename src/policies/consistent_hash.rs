//! Consistent hashing load balancing policy
//!
//! This policy implements consistent hashing to route requests to workers based on
//! session ID or user ID, ensuring that requests from the same user/session are
//! consistently routed to the same worker for better cache locality.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, RwLock};

use tracing::debug;
use tracing::info;

use super::get_healthy_worker_indices;
use super::hash_key;
use super::LoadBalancingPolicy;
use super::RequestHeaders;
use crate::core::Worker;
use crate::metrics::RouterMetrics;

/// Number of virtual nodes per physical worker (for better load distribution)
pub const VIRTUAL_NODES_PER_WORKER: u32 = 160;

type HashRing = BTreeMap<u64, String>;

#[derive(Debug, Default)]
struct RingCache {
    current_workers: Vec<String>,
    hash_ring: Arc<HashRing>,
}

/// Consistent hashing policy
///
/// Routes requests based on session ID or user ID using consistent hashing,
/// ensuring that requests from the same user/session consistently go to the same worker.
#[derive(Debug)]
pub struct ConsistentHashPolicy {
    cache: RwLock<RingCache>,
}

impl ConsistentHashPolicy {
    pub fn new() -> Self {
        Self {
            cache: RwLock::default(),
        }
    }

    /// MurmurHash64A implementation from Facebook's mcrouter/lib/fbi/hash.c
    fn murmur_hash_64a(key: &[u8], seed: u32) -> u64 {
        const M: u64 = 0xc6a4a7935bd1e995;
        const R: i32 = 47;

        let mut h = (seed as u64) ^ ((key.len() as u64).wrapping_mul(M));

        // Process 8-byte chunks
        let (chunks, remainder) = key.as_chunks::<8>();

        for chunk in chunks {
            let mut k = u64::from_le_bytes(*chunk);

            k = k.wrapping_mul(M);
            k ^= k >> R;
            k = k.wrapping_mul(M);

            h ^= k;
            h = h.wrapping_mul(M);
        }

        // Process remaining bytes
        match remainder.len() {
            7 => {
                h ^= (remainder[6] as u64) << 48;
                h ^= (remainder[5] as u64) << 40;
                h ^= (remainder[4] as u64) << 32;
                h ^= (remainder[3] as u64) << 24;
                h ^= (remainder[2] as u64) << 16;
                h ^= (remainder[1] as u64) << 8;
                h ^= remainder[0] as u64;
                h = h.wrapping_mul(M);
            }
            6 => {
                h ^= (remainder[5] as u64) << 40;
                h ^= (remainder[4] as u64) << 32;
                h ^= (remainder[3] as u64) << 24;
                h ^= (remainder[2] as u64) << 16;
                h ^= (remainder[1] as u64) << 8;
                h ^= remainder[0] as u64;
                h = h.wrapping_mul(M);
            }
            5 => {
                h ^= (remainder[4] as u64) << 32;
                h ^= (remainder[3] as u64) << 24;
                h ^= (remainder[2] as u64) << 16;
                h ^= (remainder[1] as u64) << 8;
                h ^= remainder[0] as u64;
                h = h.wrapping_mul(M);
            }
            4 => {
                h ^= (remainder[3] as u64) << 24;
                h ^= (remainder[2] as u64) << 16;
                h ^= (remainder[1] as u64) << 8;
                h ^= remainder[0] as u64;
                h = h.wrapping_mul(M);
            }
            3 => {
                h ^= (remainder[2] as u64) << 16;
                h ^= (remainder[1] as u64) << 8;
                h ^= remainder[0] as u64;
                h = h.wrapping_mul(M);
            }
            2 => {
                h ^= (remainder[1] as u64) << 8;
                h ^= remainder[0] as u64;
                h = h.wrapping_mul(M);
            }
            1 => {
                h ^= remainder[0] as u64;
                h = h.wrapping_mul(M);
            }
            _ => {}
        }

        h ^= h >> R;
        h = h.wrapping_mul(M);
        h ^= h >> R;

        h
    }

    /// Optimized MurmurHash64A for rehashing uint64_t keys (from hash.c)
    fn murmur_rehash_64a(k: u64) -> u64 {
        const M: u64 = 0xc6a4a7935bd1e995;
        const R: i32 = 47;
        const SEED: u64 = 4193360111; // From hash.c

        let mut h = SEED ^ (8u64.wrapping_mul(M)); // sizeof(uint64_t) * M

        let mut k = k;
        k = k.wrapping_mul(M);
        k ^= k >> R;
        k = k.wrapping_mul(M);

        h ^= k;
        h = h.wrapping_mul(M);

        h ^= h >> R;
        h = h.wrapping_mul(M);
        h ^= h >> R;

        h
    }

    /// FurcHash implementation from Facebook's mcrouter/lib/fbi/hash.c
    /// This is the actual consistent hash function used by Facebook
    fn furc_hash(key: &str, m: u32) -> u32 {
        const MAX_TRIES: u32 = 32;
        const FURC_SHIFT: u32 = 23;
        const FURC_CACHE_SIZE: usize = 1024;

        if m <= 1 {
            return 0;
        }

        let key_bytes = key.as_bytes();
        let mut hash_cache: Vec<u64> = Vec::with_capacity(FURC_CACHE_SIZE);
        let mut old_ord: i32 = -1;

        // Calculate d = ceil(log2(m))
        let mut d = 0;
        while m > (1u32 << d) {
            d += 1;
        }

        let mut a = d;
        for _try in 0..MAX_TRIES {
            // Generate bits until we find a 1 bit or run out of depth
            while !Self::furc_get_bit(key_bytes, a, &mut hash_cache, &mut old_ord) {
                if d == 0 {
                    return 0;
                }
                d -= 1;
                a = d;
            }

            a += FURC_SHIFT;
            let mut num = 1u32;

            // Build the number bit by bit
            for _ in 0..d.saturating_sub(1) {
                num = (num << 1)
                    | Self::furc_get_bit(key_bytes, a, &mut hash_cache, &mut old_ord) as u32;
                a += FURC_SHIFT;
            }

            if num < m {
                return num;
            }
        }

        // Give up and return 0, which is always a legal value
        0
    }

    /// Bit generator function from furc_hash (from hash.c)
    fn furc_get_bit(key: &[u8], idx: u32, hash_cache: &mut Vec<u64>, old_ord: &mut i32) -> bool {
        const SEED: u32 = 4193360111;

        let ord = (idx >> 6) as i32; // idx / 64

        // Extend hash cache if needed
        if *old_ord < ord {
            for n in (*old_ord + 1)..=ord {
                let hash_value = if n == 0 {
                    Self::murmur_hash_64a(key, SEED)
                } else {
                    Self::murmur_rehash_64a(hash_cache[(n - 1) as usize])
                };

                // Ensure cache has enough capacity
                if hash_cache.len() <= n as usize {
                    hash_cache.resize((n as usize) + 1, 0);
                }
                hash_cache[n as usize] = hash_value;
            }
            *old_ord = ord;
        }

        // Extract the bit
        let hash_val = hash_cache[ord as usize];
        let bit_pos = idx & 0x3f; // idx % 64
        (hash_val >> bit_pos) & 0x1 != 0
    }

    /// Facebook-style hash function using furc_hash for consistent hashing
    pub fn fbi_hash(key: &str) -> u64 {
        // Use furc_hash with a large modulus to get good distribution
        // Then expand to u64 for our hash ring
        const LARGE_MODULUS: u32 = (1u32 << 23) - 1; // Max furc_hash modulus

        let furc_result = Self::furc_hash(key, LARGE_MODULUS);

        // Expand the 23-bit furc result to 64-bit by using MurmurHash
        // This gives us the full 64-bit space while preserving consistency
        Self::murmur_hash_64a(
            &furc_result.to_le_bytes(),
            4193360111, // Same seed as furc_hash
        )
    }

    /// Update the hash ring when workers change
    fn update_hash_ring(&self, workers: &[Arc<dyn Worker>]) -> Arc<HashRing> {
        let worker_urls: Vec<String> = workers.iter().map(|w| w.url().to_string()).collect();

        // Check if workers have changed
        {
            let cache = self.cache.read().unwrap();
            if cache.current_workers == worker_urls {
                return Arc::clone(&cache.hash_ring);
            }
        }

        // Rebuild hash ring
        let mut new_ring = BTreeMap::new();

        for worker_url in &worker_urls {
            // Create virtual nodes for better distribution
            for i in 0..VIRTUAL_NODES_PER_WORKER {
                let virtual_key = format!("{}:{}", worker_url, i);
                let hash_value = Self::fbi_hash(&virtual_key);
                new_ring.insert(hash_value, worker_url.clone());
            }
        }

        let ring = Arc::new(new_ring);
        *self.cache.write().unwrap() = RingCache {
            current_workers: worker_urls,
            hash_ring: Arc::clone(&ring),
        };

        info!(
            "Updated consistent hash ring with {} workers and {} virtual nodes",
            workers.len(),
            workers.len() as u32 * VIRTUAL_NODES_PER_WORKER
        );
        ring
    }

    /// Find the worker for a given hash key using consistent hashing
    fn find_worker_by_hash(ring: &HashRing, hash_value: u64) -> Option<String> {
        if ring.is_empty() {
            return None;
        }

        // Find the first worker with hash >= our hash value
        // If none found, wrap around to the first worker (smallest hash)
        let selected_worker = ring
            .range(hash_value..)
            .next()
            .or_else(|| ring.iter().next())
            .map(|(_, worker_url)| worker_url.clone());

        if let Some(ref worker) = selected_worker {
            debug!(
                "Consistent hash: hash={:016x} -> worker='{}'",
                hash_value, worker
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
        let ring = self.update_hash_ring(workers);

        // Extract hash key with priority: headers > body > fallback
        let hash_key = hash_key::extract_hash_key(request_text, headers);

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
        let hash = Self::fbi_hash(&hash_key);
        let target_worker_url = match Self::find_worker_by_hash(&ring, hash) {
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
                RouterMetrics::record_processed_request(worker_url);
                RouterMetrics::record_policy_decision(self.name(), worker_url);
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
                if workers[idx].is_healthy() && workers[idx].circuit_breaker().can_execute() {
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
                    RouterMetrics::record_processed_request(worker_url);
                    RouterMetrics::record_policy_decision(self.name(), worker_url);

                    Some(idx)
                } else {
                    // Walk clockwise from the owner's virtual node, wrapping once.
                    let eligible: HashMap<_, _> = healthy_indices
                        .iter()
                        .copied()
                        .filter(|&i| i != idx)
                        .map(|i| (workers[i].url(), i))
                        .collect();
                    if eligible.is_empty() {
                        return None;
                    }
                    let fallback_idx = ring
                        .range(hash..)
                        .chain(ring.range(..hash))
                        .skip(1)
                        .find_map(|(_, url)| eligible.get(url.as_str()).copied())?;
                    debug!(
                        "Target worker '{}' unavailable, using '{}'",
                        workers[idx].url(),
                        workers[fallback_idx].url()
                    );
                    let worker_url = workers[fallback_idx].url();

                    workers[fallback_idx].increment_processed();
                    RouterMetrics::record_processed_request(worker_url);
                    RouterMetrics::record_policy_decision(self.name(), worker_url);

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
                let worker_url = workers[fallback_idx].url();

                workers[fallback_idx].increment_processed();
                RouterMetrics::record_processed_request(worker_url);
                RouterMetrics::record_policy_decision(self.name(), worker_url);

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
        *self.cache.write().unwrap() = RingCache::default();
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

    fn workers(urls: &[&str]) -> Vec<Arc<dyn Worker>> {
        urls.iter()
            .map(|url| {
                Arc::new(BasicWorker::new((*url).to_owned(), WorkerType::Regular))
                    as Arc<dyn Worker>
            })
            .collect()
    }

    #[test]
    fn empty_pool_preserves_cached_ring() {
        let policy = ConsistentHashPolicy::new();
        let pool = workers(&["w1", "w2"]);
        let cached = policy.update_hash_ring(&pool);
        assert_eq!(policy.select_worker(&[], None), None);
        assert!(Arc::ptr_eq(&cached, &policy.update_hash_ring(&pool)));
    }

    #[test]
    fn request_keeps_its_ring_after_pool_replacement() {
        let policy = ConsistentHashPolicy::new();
        let pool = workers(&["w1", "w2"]);
        let first = policy.update_hash_ring(&pool);
        let other = policy.update_hash_ring(&workers(&["w1", "w3"]));
        let hash = ConsistentHashPolicy::fbi_hash("w2:0");
        assert_eq!(first.get(&hash).map(String::as_str), Some("w2"));
        assert!(!other.contains_key(&hash));
    }

    #[test]
    fn failover_wraps_past_open_breaker_and_unhealthy_successor() {
        let policy = ConsistentHashPolicy::new();
        // Header-derived routing keys carry this prefix. Using it for the fixture
        // URLs lets the request land exactly on the last virtual node.
        let mut pool = workers(&[
            "header:x-session-id:w1",
            "header:x-session-id:w2",
            "header:x-session-id:w3",
            "header:x-session-id:w4",
        ]);
        let ring = policy.update_hash_ring(&pool);
        let (&last_hash, owner_url) = ring.last_key_value().unwrap();
        let index = |url: &String| pool.iter().position(|w| w.url() == url).unwrap();
        let owner = index(owner_url);
        let key = (0..VIRTUAL_NODES_PER_WORKER)
            .map(|i| format!("{}:{i}", pool[owner].url()))
            .find(|key| ConsistentHashPolicy::fbi_hash(key) == last_hash)
            .unwrap();
        let headers = RequestHeaders::from([(
            "x-session-id".to_owned(),
            key.strip_prefix("header:x-session-id:").unwrap().to_owned(),
        )]);
        let pick = |pool: &[Arc<dyn Worker>]| {
            policy
                .select_worker_with_headers(pool, None, Some(&headers))
                .unwrap()
        };
        assert_eq!(pick(&pool), owner);
        let next = ring.values().map(index).find(|&idx| idx != owner).unwrap();
        let winner = ring
            .values()
            .map(index)
            .find(|&idx| idx != owner && idx != next)
            .unwrap();
        for _ in 0..crate::core::circuit_breaker::CircuitBreakerConfig::default().failure_threshold
        {
            pool[owner].circuit_breaker().record_failure();
        }
        assert!(!pool[owner].circuit_breaker().can_execute());
        pool[next].set_healthy(false);
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let expected_url = pool[winner].url().to_owned();
        metrics::with_local_recorder(&recorder, || assert_eq!(pick(&pool), winner));
        let metrics = recorder.handle().render();
        for name in [
            "vllm_router_processed_requests_total",
            "vllm_router_policy_decisions_total",
        ] {
            let samples: Vec<_> = metrics
                .lines()
                .filter(|line| line.starts_with(name))
                .collect();
            assert_eq!(samples.len(), 1, "{metrics}");
            assert!(
                samples[0].contains(&format!("worker=\"{expected_url}\"")),
                "{metrics}"
            );
            assert!(samples[0].ends_with(" 1"), "{metrics}");
        }
        pool.reverse();
        assert_eq!(pool[pick(&pool)].url(), expected_url);
        pool.reverse();
        assert_eq!(pool[winner].processed_requests(), 2);
        assert_eq!(pool[owner].processed_requests(), 1);
        assert_eq!(pool[next].processed_requests(), 0);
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
}
