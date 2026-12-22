// vLLM Service Discovery Implementation
// This module implements service discovery for vLLM P2P NCCL and MoRI-IO
// connector coordination

use crate::config::KvConnector;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::broadcast;
use tracing::{debug, info, warn};

/// Default ping timeout in seconds
const DEFAULT_PING_SECONDS: u64 = 5;

/// Service type for registration
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ServiceType {
    Prefill,
    Decode,
}

impl std::fmt::Display for ServiceType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ServiceType::Prefill => write!(f, "P"),
            ServiceType::Decode => write!(f, "D"),
        }
    }
}

/// Service registration data
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServiceRegistration {
    #[serde(rename = "type")]
    pub service_type: String, // "P" or "D"
    pub http_address: String,
    pub zmq_address: String,
}

/// MoRI-IO transfer mode, determined from the first instance registration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoriIOTransferMode {
    Read,
    Write,
}

/// MoRI-IO-specific service registration data.
#[derive(Debug, Clone, Deserialize)]
pub struct MoriIOServiceRegistration {
    #[serde(flatten)]
    pub base: ServiceRegistration,
    pub transfer_mode: String, // "READ" or "WRITE"
    #[serde(default = "default_one")]
    pub tp_size: usize,
    #[serde(default)]
    pub dp_size: Option<usize>,
}

fn default_one() -> usize {
    1
}

impl MoriIOServiceRegistration {
    pub fn parsed_transfer_mode(&self) -> Option<MoriIOTransferMode> {
        match self.transfer_mode.as_str() {
            "READ" => Some(MoriIOTransferMode::Read),
            "WRITE" => Some(MoriIOTransferMode::Write),
            _ => None,
        }
    }
}

/// Service instance with expiration timestamp
#[derive(Debug, Clone)]
pub struct ServiceInstance {
    pub zmq_address: String,
    pub expires_at: u64, // Unix timestamp
    pub tp_size: usize,
    pub dp_size: Option<usize>,
}

/// Heartbeats retain both identities. Replacement invalidates native pins
/// (generation) and bypass registrations (weak sender handles) together.
#[derive(Debug)]
struct RegistrationIdentity {
    sender: Arc<[u8]>,
    generation: u64,
}

/// One discovered registration, copied out of the registry for candidate
/// construction. `generation` is part of the discovered-worker cache key.
#[derive(Clone, Debug)]
pub(super) struct DiscoveredInstance {
    pub http_address: String,
    pub dp_size: Option<usize>,
    pub generation: u64,
}

type Instances = Mutex<HashMap<String, (ServiceInstance, RegistrationIdentity)>>;
type Snapshot<T> = (String, T, Option<usize>);

/// Service registry maintaining prefill and decode instances
#[derive(Debug)]
pub struct ServiceRegistry {
    prefill_instances: Arc<Instances>,
    decode_instances: Arc<Instances>,
    shutdown_tx: Option<broadcast::Sender<()>>,
    /// Set on first MoRI-IO registration; subsequent mismatches are rejected.
    pub moriio_transfer_mode: Arc<OnceLock<MoriIOTransferMode>>,
    next_generation: Arc<AtomicU64>,
}

/// Deserialize a registration message according to the active KV connector.
/// Returns the parsed `ServiceRegistration` and, for MoRI-IO, the validated transfer mode.
/// Returns `None` if the message should be dropped (parse error, unknown mode, or
/// transfer-mode mismatch). The caller is responsible for committing the transfer mode
/// to the `OnceLock` only after the service type has been validated.
fn parse_registration(
    message_data: &[u8],
    remote_address: &[u8],
    kv_connector: KvConnector,
    stored_transfer_mode: Option<MoriIOTransferMode>,
) -> Option<(
    ServiceRegistration,
    Option<MoriIOTransferMode>,
    usize,
    Option<usize>,
)> {
    if matches!(kv_connector, KvConnector::MoriIO) {
        let reg: MoriIOServiceRegistration = match rmp_serde::from_slice(message_data) {
            Ok(r) => r,
            Err(e) => {
                warn!("Failed to parse MoRI-IO service registration: {}", e);
                return None;
            }
        };
        let mode = match reg.parsed_transfer_mode() {
            Some(m) => m,
            None => {
                warn!(
                    "Unknown MoRI-IO transfer_mode '{}' from {}; skipping",
                    reg.transfer_mode,
                    String::from_utf8_lossy(remote_address)
                );
                return None;
            }
        };
        // Check for mismatch against already-committed mode without committing yet.
        if let Some(stored) = stored_transfer_mode {
            if stored != mode {
                warn!(
                    "MoRI-IO transfer_mode mismatch: expected {:?}, got {:?} from {}; skipping",
                    stored,
                    mode,
                    String::from_utf8_lossy(remote_address)
                );
                return None;
            }
        }
        Some((reg.base, Some(mode), reg.tp_size, reg.dp_size))
    } else {
        match rmp_serde::from_slice(message_data) {
            Ok(data) => Some((data, None, 1, None)),
            Err(e) => {
                warn!("Failed to parse service registration: {}", e);
                None
            }
        }
    }
}

impl Default for ServiceRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ServiceRegistry {
    /// Create a new service registry
    pub fn new() -> Self {
        Self {
            prefill_instances: Arc::new(Mutex::new(HashMap::new())),
            decode_instances: Arc::new(Mutex::new(HashMap::new())),
            shutdown_tx: None,
            moriio_transfer_mode: Arc::new(OnceLock::new()),
            next_generation: Arc::new(AtomicU64::new(1)),
        }
    }

    fn issue_generation(next_generation: &AtomicU64) -> u64 {
        next_generation.fetch_add(1, Ordering::Relaxed)
    }

    /// Only a heartbeat for the same live registration keeps its sender
    /// handle and generation. Native pins and the bypass must agree about
    /// replacements, even before the periodic expiry cleanup runs.
    fn upsert_instance(
        instances: &Instances,
        next_generation: &AtomicU64,
        http_address: String,
        instance: ServiceInstance,
        sender: &[u8],
    ) -> bool {
        let mut guard = instances.lock().unwrap();
        if let Some((old, owner)) = guard.get_mut(&http_address) {
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_secs();
            if old.expires_at > now
                && owner.sender.as_ref() == sender
                && old.zmq_address == instance.zmq_address
                && old.tp_size == instance.tp_size
                && old.dp_size == instance.dp_size
            {
                old.expires_at = instance.expires_at;
                return false;
            }
        }
        let identity = RegistrationIdentity {
            sender: Arc::from(sender),
            generation: Self::issue_generation(next_generation),
        };
        guard.insert(http_address, (instance, identity)).is_none()
    }

    /// Start the ZMQ service discovery listener
    pub async fn start_listener(
        &mut self,
        bind_address: &str,
        kv_connector: KvConnector,
    ) -> Result<(), String> {
        info!(
            "Starting vLLM service discovery listener on {}",
            bind_address
        );

        let (shutdown_tx, mut shutdown_rx) = broadcast::channel(1);
        self.shutdown_tx = Some(shutdown_tx);

        let prefill_instances = Arc::clone(&self.prefill_instances);
        let decode_instances = Arc::clone(&self.decode_instances);
        let moriio_transfer_mode = Arc::clone(&self.moriio_transfer_mode);
        let next_generation = Arc::clone(&self.next_generation);
        let bind_addr = bind_address.to_string();

        tokio::spawn(async move {
            // Initialize ZMQ context and socket
            let context = zmq::Context::new();
            let router_socket = context.socket(zmq::ROUTER).unwrap();

            if let Err(e) = router_socket.bind(&format!("tcp://{}", bind_addr)) {
                warn!("Failed to bind ZMQ socket to {}: {}", bind_addr, e);
                return;
            }

            info!("ZMQ service discovery bound to tcp://{}", bind_addr);

            // Set non-blocking mode for graceful shutdown
            router_socket.set_rcvtimeo(1000).unwrap(); // 1 second timeout

            loop {
                // Check for shutdown signal
                if shutdown_rx.try_recv().is_ok() {
                    info!("Service discovery shutting down");
                    break;
                }

                // Try to receive a message
                match router_socket.recv_multipart(zmq::DONTWAIT) {
                    Ok(message_parts) => {
                        if message_parts.len() >= 2 {
                            let remote_address = message_parts[0].clone();
                            let message_data = &message_parts[1];

                            Self::handle_registration_message(
                                message_data,
                                &remote_address,
                                &prefill_instances,
                                &decode_instances,
                                kv_connector,
                                &moriio_transfer_mode,
                                &next_generation,
                            )
                            .await;
                        }
                    }
                    Err(zmq::Error::EAGAIN) => {
                        // No message available, continue
                        tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;
                    }
                    Err(e) => {
                        warn!("ZMQ receive error: {}", e);
                        tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;
                    }
                }

                // Clean up expired instances periodically
                Self::cleanup_expired_instances(&prefill_instances, &decode_instances).await;
            }
        });

        Ok(())
    }

    /// Handle incoming service registration message
    async fn handle_registration_message(
        message_data: &[u8],
        remote_address: &[u8],
        prefill_instances: &Instances,
        decode_instances: &Instances,
        kv_connector: KvConnector,
        moriio_transfer_mode: &Arc<OnceLock<MoriIOTransferMode>>,
        next_generation: &AtomicU64,
    ) {
        let (data, parsed_mode, tp_size, dp_size) = match parse_registration(
            message_data,
            remote_address,
            kv_connector,
            moriio_transfer_mode.get().copied(),
        ) {
            Some(parsed) => parsed,
            None => return,
        };

        let current_time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();

        let instance = ServiceInstance {
            zmq_address: data.zmq_address.clone(),
            expires_at: current_time + DEFAULT_PING_SECONDS,
            tp_size,
            dp_size,
        };

        let remote_addr_str = String::from_utf8_lossy(remote_address);

        match data.service_type.as_str() {
            "P" | "D" => {
                // Commit transfer mode only after service type is confirmed valid.
                if let Some(mode) = parsed_mode {
                    if moriio_transfer_mode.set(mode).is_ok() {
                        info!("MoRI-IO transfer mode set to {:?}", mode);
                    }
                }
            }
            _ => {}
        }

        let register = |instances: &Instances| {
            Self::upsert_instance(
                instances,
                next_generation,
                data.http_address.clone(),
                instance,
                remote_address,
            )
        };
        match data.service_type.as_str() {
            "P" => {
                if register(prefill_instances) {
                    info!(
                        "🔵Add Prefill [HTTP:{}, ZMQ:{}]",
                        data.http_address, data.zmq_address
                    );
                } else {
                    debug!(
                        "🔄Update Prefill [HTTP:{}, ZMQ:{}]",
                        data.http_address, data.zmq_address
                    );
                }
            }
            "D" => {
                if register(decode_instances) {
                    info!(
                        "🔵Add Decode [HTTP:{}, ZMQ:{}]",
                        data.http_address, data.zmq_address
                    );
                } else {
                    debug!(
                        "🔄Update Decode [HTTP:{}, ZMQ:{}]",
                        data.http_address, data.zmq_address
                    );
                }
            }
            _ => {
                warn!(
                    "Unknown service type '{}' from {}",
                    data.service_type, remote_addr_str
                );
            }
        }
    }

    /// Clean up expired service instances
    async fn cleanup_expired_instances(
        prefill_instances: &Instances,
        decode_instances: &Instances,
    ) {
        let current_time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();

        // Clean prefill instances
        {
            let mut prefill = prefill_instances.lock().unwrap();
            let expired_keys: Vec<_> = prefill
                .iter()
                .filter(|(_, (instance, _))| instance.expires_at <= current_time)
                .map(|(key, _)| key.clone())
                .collect();

            for key in expired_keys {
                if let Some((instance, _)) = prefill.remove(&key) {
                    info!(
                        "🔴Remove Prefill [HTTP:{}, ZMQ:{}, expired]",
                        key, instance.zmq_address
                    );
                }
            }
        }

        // Clean decode instances
        {
            let mut decode = decode_instances.lock().unwrap();
            let expired_keys: Vec<_> = decode
                .iter()
                .filter(|(_, (instance, _))| instance.expires_at <= current_time)
                .map(|(key, _)| key.clone())
                .collect();

            for key in expired_keys {
                if let Some((instance, _)) = decode.remove(&key) {
                    info!(
                        "🔴Remove Decode [HTTP:{}, ZMQ:{}, expired]",
                        key, instance.zmq_address
                    );
                }
            }
        }
    }

    /// Register a service manually (fallback mode)
    pub fn register_service(
        &self,
        http_address: String,
        zmq_address: String,
        service_type: ServiceType,
    ) {
        let current_time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();

        let instance = ServiceInstance {
            zmq_address: zmq_address.clone(),
            expires_at: current_time + DEFAULT_PING_SECONDS,
            tp_size: 1,
            dp_size: Some(1),
        };
        match service_type {
            ServiceType::Prefill => {
                Self::upsert_instance(
                    &self.prefill_instances,
                    &self.next_generation,
                    http_address.clone(),
                    instance.clone(),
                    &[],
                );
                info!(
                    "🔵Manual register Prefill [HTTP:{}, ZMQ:{}]",
                    http_address, zmq_address
                );
            }
            ServiceType::Decode => {
                Self::upsert_instance(
                    &self.decode_instances,
                    &self.next_generation,
                    http_address.clone(),
                    instance.clone(),
                    &[],
                );
                info!(
                    "🔵Manual register Decode [HTTP:{}, ZMQ:{}]",
                    http_address, zmq_address
                );
            }
        }
    }

    /// Get tp_size and dp_size for a given HTTP address (from registration payload).
    pub fn get_tp_dp_size(&self, http_address: &str, service_type: ServiceType) -> (usize, usize) {
        let instances = match service_type {
            ServiceType::Prefill => &self.prefill_instances,
            ServiceType::Decode => &self.decode_instances,
        };
        let guard = instances.lock().unwrap();
        guard
            .get(http_address)
            .map(|(i, _)| (i.tp_size, i.dp_size.unwrap_or(1)))
            .unwrap_or((1, 1))
    }

    /// Snapshot all live endpoints and their optional DP sizes under a
    /// single registry lock.
    pub fn get_instance_snapshots(
        &self,
        service_type: ServiceType,
    ) -> Vec<(String, String, Option<usize>)> {
        self.live_snapshots(service_type, |http, instance, _| {
            (
                http.to_owned(),
                instance.zmq_address.clone(),
                instance.dp_size,
            )
        })
    }

    /// Native P/D needs live endpoints with their generation from the same
    /// registry read, even before the next expiry cleanup pass.
    pub(super) fn live_instance_snapshots(
        &self,
        service_type: ServiceType,
    ) -> Vec<DiscoveredInstance> {
        self.live_snapshots(service_type, |http, instance, generation| {
            DiscoveredInstance {
                http_address: http.to_owned(),
                dp_size: instance.dp_size,
                generation,
            }
        })
    }

    fn live_snapshots<T>(
        &self,
        service_type: ServiceType,
        project: impl Fn(&str, &ServiceInstance, u64) -> T,
    ) -> Vec<T> {
        let instances = match service_type {
            ServiceType::Prefill => &self.prefill_instances,
            ServiceType::Decode => &self.decode_instances,
        };
        let guard = instances.lock().unwrap();
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        guard
            .iter()
            .filter(|(_, (instance, _))| instance.expires_at > now)
            .map(|(http, (instance, identity))| project(http, instance, identity.generation))
            .collect()
    }

    pub(super) fn registrations(&self, service_type: ServiceType) -> Vec<Snapshot<Weak<[u8]>>> {
        let instances = match service_type {
            ServiceType::Prefill => &self.prefill_instances,
            ServiceType::Decode => &self.decode_instances,
        };
        let guard = instances.lock().unwrap();
        guard
            .iter()
            .map(|(http, (instance, identity))| {
                (
                    http.clone(),
                    Arc::downgrade(&identity.sender),
                    instance.dp_size,
                )
            })
            .collect()
    }

    /// All registered endpoints of one service type as `(http_address, zmq_address)`.
    /// Program scheduling only needs the endpoints; DP sizes stay available
    /// through `get_instance_snapshots` and `get_reported_dp_size`.
    pub fn get_prefill_instances(&self) -> Vec<(String, String)> {
        Self::instance_pairs(self.get_instance_snapshots(ServiceType::Prefill))
    }

    /// All registered decode endpoints as `(http_address, zmq_address)`.
    pub fn get_decode_instances(&self) -> Vec<(String, String)> {
        Self::instance_pairs(self.get_instance_snapshots(ServiceType::Decode))
    }

    fn instance_pairs(snapshots: Vec<(String, String, Option<usize>)>) -> Vec<(String, String)> {
        snapshots
            .into_iter()
            .map(|(http, zmq, _)| (http, zmq))
            .collect()
    }

    /// DP size the registration supplied, if any. Distinguishes an explicit
    /// `dp_size=1` from an unreported size so callers fall back to the router
    /// configuration only when the engine said nothing.
    pub fn get_reported_dp_size(
        &self,
        http_address: &str,
        service_type: ServiceType,
    ) -> Option<usize> {
        let instances = match service_type {
            ServiceType::Prefill => &self.prefill_instances,
            ServiceType::Decode => &self.decode_instances,
        };
        let guard = instances.lock().unwrap();
        guard.get(http_address).and_then(|(i, _)| i.dp_size)
    }

    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn register_test_instance(
        &self,
        http_address: String,
        zmq_address: String,
        service_type: ServiceType,
        tp_size: usize,
        dp_size: Option<usize>,
    ) {
        let instance = ServiceInstance {
            zmq_address,
            expires_at: u64::MAX,
            tp_size,
            dp_size,
        };
        let instances = match service_type {
            ServiceType::Prefill => &self.prefill_instances,
            ServiceType::Decode => &self.decode_instances,
        };
        Self::upsert_instance(
            instances,
            &self.next_generation,
            http_address,
            instance,
            &[],
        );
    }

    /// Drop one registration the way expiry cleanup does, so the next
    /// register of the same address is a new generation.
    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn drop_registration_for_test(&self, http_address: &str, service_type: ServiceType) {
        let instances = match service_type {
            ServiceType::Prefill => &self.prefill_instances,
            ServiceType::Decode => &self.decode_instances,
        };
        instances.lock().unwrap().remove(http_address);
    }

    /// Get ZMQ address for a given HTTP address
    pub fn get_zmq_address(&self, http_address: &str, service_type: ServiceType) -> Option<String> {
        let instances = match service_type {
            ServiceType::Prefill => &self.prefill_instances,
            ServiceType::Decode => &self.decode_instances,
        };

        let guard = instances.lock().unwrap();
        guard
            .get(http_address)
            .map(|(instance, _)| instance.zmq_address.clone())
    }

    /// Get instance count for debugging
    pub fn get_instance_counts(&self) -> (usize, usize) {
        let prefill_count = self.prefill_instances.lock().unwrap().len();
        let decode_count = self.decode_instances.lock().unwrap().len();
        (prefill_count, decode_count)
    }

    /// Shutdown the service discovery
    pub fn shutdown(&self) {
        if let Some(ref tx) = self.shutdown_tx {
            let _ = tx.send(());
        }
    }
}

impl Drop for ServiceRegistry {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    fn make_moriio_msgpack(service_type: &str, transfer_mode: &str) -> Vec<u8> {
        // rmp_serde::to_vec_named produces msgpack — suitable for our deserializer.
        rmp_serde::to_vec_named(&serde_json::json!({
            "type": service_type,
            "http_address": "1.2.3.4:8000",
            "zmq_address": "host:1.2.3.4,handshake:6301,notify:61005",
            "transfer_mode": transfer_mode,
        }))
        .unwrap()
    }

    #[test]
    fn test_moriio_service_registration_deserializes_read() {
        let bytes = make_moriio_msgpack("P", "READ");
        let reg: MoriIOServiceRegistration = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(reg.base.service_type, "P");
        assert_eq!(reg.base.http_address, "1.2.3.4:8000");
        assert_eq!(reg.parsed_transfer_mode(), Some(MoriIOTransferMode::Read));
    }

    #[test]
    fn test_moriio_service_registration_deserializes_write() {
        let bytes = make_moriio_msgpack("D", "WRITE");
        let reg: MoriIOServiceRegistration = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(reg.base.service_type, "D");
        assert_eq!(reg.parsed_transfer_mode(), Some(MoriIOTransferMode::Write));
    }

    #[test]
    fn test_moriio_transfer_mode_mismatch_rejected() {
        let bytes = make_moriio_msgpack("P", "WRITE");
        // Stored mode is READ; incoming is WRITE — should be rejected.
        let result = parse_registration(
            &bytes,
            b"peer",
            KvConnector::MoriIO,
            Some(MoriIOTransferMode::Read),
        );
        assert!(result.is_none());
    }

    #[test]
    fn test_moriio_transfer_mode_consistent_registration_accepted() {
        let bytes = make_moriio_msgpack("P", "WRITE");
        // Stored mode matches incoming mode — should be accepted.
        let result = parse_registration(
            &bytes,
            b"peer",
            KvConnector::MoriIO,
            Some(MoriIOTransferMode::Write),
        );
        assert!(result.is_some());
        let (_, mode, _, _) = result.unwrap();
        assert_eq!(mode, Some(MoriIOTransferMode::Write));
    }

    #[test]
    fn test_moriio_registration_dp_size_defaults_to_none() {
        // Omitted dp_size must surface as None (not 1) so the router can
        // distinguish "engine reported a single rank" from "engine did not
        // report" when applying the intra-node DP fallback — the difference
        // that decides whether a single-DP engine gets phantom-expanded.
        let bytes = make_moriio_msgpack("P", "WRITE");
        let reg: MoriIOServiceRegistration = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(reg.dp_size, None);

        let mut payload = serde_json::json!({
            "type": "D",
            "http_address": "1.2.3.4:8001",
            "zmq_address": "host:1.2.3.4,handshake:6301,notify:61005",
            "transfer_mode": "WRITE",
        });
        payload["dp_size"] = serde_json::json!(4);
        let bytes = rmp_serde::to_vec_named(&payload).unwrap();
        let reg: MoriIOServiceRegistration = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(reg.dp_size, Some(4));
    }

    #[test]
    fn public_snapshots_preserve_endpoint_tuples_and_optional_dp_size() {
        let registry = ServiceRegistry::new();
        for dp_size in [None, Some(1), Some(4)] {
            let instance = ServiceInstance {
                zmq_address: "worker:9001".into(),
                expires_at: u64::MAX,
                tp_size: 2,
                dp_size,
            };
            ServiceRegistry::upsert_instance(
                &registry.decode_instances,
                &registry.next_generation,
                "worker:8001".into(),
                instance,
                &[],
            );
            let (http, zmq, reported_dp) = registry
                .get_instance_snapshots(ServiceType::Decode)
                .pop()
                .unwrap();
            assert_eq!(http, "worker:8001");
            assert_eq!(zmq, "worker:9001");
            assert_eq!(reported_dp, dp_size);
        }
    }

    #[tokio::test]
    async fn live_registration_keeps_only_true_heartbeats_in_the_same_generation() {
        let registry = ServiceRegistry::new();
        let addr = "worker:8001";
        let register = async |sender: u8, port: u16, tp: u32, dp: u32| {
            let data = rmp_serde::to_vec_named(&serde_json::json!({
                "type":"D", "http_address":addr,
                "zmq_address":format!("worker:{port}"),
                "transfer_mode":"WRITE", "tp_size":tp, "dp_size":dp
            }))
            .unwrap();
            ServiceRegistry::handle_registration_message(
                &data,
                &[sender],
                &registry.prefill_instances,
                &registry.decode_instances,
                KvConnector::MoriIO,
                &registry.moriio_transfer_mode,
                &registry.next_generation,
            )
            .await;
            registry.live_instance_snapshots(ServiceType::Decode)[0].generation
        };
        let first = register(1, 9000, 1, 1).await;
        let owner = registry.registrations(ServiceType::Decode)[0].1.clone();
        assert_eq!(register(1, 9000, 1, 1).await, first);
        assert!(owner.upgrade().is_some());
        let sender = register(2, 9000, 1, 1).await;
        assert_ne!(sender, first);
        assert!(owner.upgrade().is_none());
        let address = register(2, 9001, 1, 1).await;
        assert_ne!(address, sender);
        let tp = register(2, 9001, 2, 1).await;
        assert_ne!(tp, address);
        let dp = register(2, 9001, 2, 2).await;
        assert_ne!(dp, tp);
        // Expiry before the next cleanup pass must invalidate the pin too.
        registry
            .decode_instances
            .lock()
            .unwrap()
            .get_mut(addr)
            .unwrap()
            .0
            .expires_at = 0;
        assert!(registry
            .live_instance_snapshots(ServiceType::Decode)
            .is_empty());
        // Program dispatch also rechecks the public endpoint view after a wait.
        assert!(registry.get_decode_instances().is_empty());
        assert_ne!(register(2, 9001, 2, 2).await, dp);
    }

    #[test]
    fn heartbeat_keeps_generation_and_reregister_after_drop_changes_it() {
        let registry = ServiceRegistry::new();
        registry.register_service(
            "10.0.0.1:8001".to_string(),
            String::new(),
            ServiceType::Prefill,
        );
        let first = registry.live_instance_snapshots(ServiceType::Prefill)[0].generation;
        registry.register_service(
            "10.0.0.1:8001".to_string(),
            String::new(),
            ServiceType::Prefill,
        );
        let heartbeat = registry.live_instance_snapshots(ServiceType::Prefill)[0].generation;
        assert_eq!(heartbeat, first);

        registry.drop_registration_for_test("10.0.0.1:8001", ServiceType::Prefill);
        registry.register_service(
            "10.0.0.1:8001".to_string(),
            String::new(),
            ServiceType::Prefill,
        );
        let replaced = registry.live_instance_snapshots(ServiceType::Prefill)[0].generation;
        assert_ne!(replaced, first);
    }
}
