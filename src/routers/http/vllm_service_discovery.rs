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

/// One live registration. `generation` stays off [`ServiceInstance`] so a
/// caller that builds that public struct does not have to name it.
#[derive(Debug)]
struct RegisteredInstance {
    instance: ServiceInstance,
    sender: Arc<[u8]>,
    /// Only a heartbeat from the same live sender and endpoint keeps a pin.
    generation: u64,
}

// Each registration owns its sender handle until replacement, including across heartbeats.
type Instances = Mutex<HashMap<String, RegisteredInstance>>;
/// `(http_address, value, registered DP size)` of one registration.
pub(super) type Snapshot<T> = (String, T, Option<usize>);

/// Service registry maintaining prefill and decode instances
#[derive(Debug)]
pub struct ServiceRegistry {
    prefill_instances: Arc<Instances>,
    decode_instances: Arc<Instances>,
    shutdown_tx: Option<broadcast::Sender<()>>,
    pub(super) bound_endpoint: Option<String>,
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
            bound_endpoint: None,
            moriio_transfer_mode: Arc::new(OnceLock::new()),
            next_generation: Arc::new(AtomicU64::new(1)),
        }
    }

    /// Insert or refresh one registration.
    fn upsert_instance(
        instances: &Instances,
        next_generation: &AtomicU64,
        http_address: String,
        instance: ServiceInstance,
        sender: &[u8],
    ) -> bool {
        let mut instances = instances.lock().unwrap();
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        if let Some(old) = instances.get_mut(&http_address) {
            if old.instance.expires_at > now
                && old.sender.as_ref() == sender
                && old.instance.zmq_address == instance.zmq_address
                && old.instance.tp_size == instance.tp_size
                && old.instance.dp_size == instance.dp_size
            {
                old.instance.expires_at = instance.expires_at;
                return false;
            }
        }
        let generation = next_generation.fetch_add(1, Ordering::Relaxed);
        instances
            .insert(
                http_address,
                RegisteredInstance {
                    instance,
                    sender: Arc::from(sender),
                    generation,
                },
            )
            .is_none()
    }

    /// Start the ZMQ service discovery listener
    pub async fn start_listener(
        &mut self,
        bind_address: &str,
        kv_connector: KvConnector,
    ) -> Result<(), String> {
        // The caller must know if the address is unavailable before it starts
        // waiting for registrations. Only the receive loop runs in the background.
        if bind_address.contains('\0') {
            return Err("ZMQ bind address contains a null byte".into());
        }
        let router_socket = zmq::Context::new()
            .socket(zmq::ROUTER)
            .map_err(|e| format!("Failed to create ZMQ discovery socket: {e}"))?;
        router_socket
            .bind(&format!("tcp://{bind_address}"))
            .map_err(|e| format!("Failed to bind ZMQ socket to {bind_address}: {e}"))?;
        let endpoint = router_socket
            .get_last_endpoint()
            .map_err(|e| format!("Failed to read ZMQ endpoint for {bind_address}: {e}"))?
            .map_err(|_| "ZMQ discovery endpoint is not UTF-8")?;
        info!("ZMQ service discovery bound to {endpoint}");

        self.shutdown();
        let (shutdown_tx, mut shutdown_rx) = broadcast::channel(1);
        self.shutdown_tx = Some(shutdown_tx);
        self.bound_endpoint = Some(endpoint);

        let prefill_instances = Arc::clone(&self.prefill_instances);
        let decode_instances = Arc::clone(&self.decode_instances);
        let moriio_transfer_mode = Arc::clone(&self.moriio_transfer_mode);
        let next_generation = Arc::clone(&self.next_generation);

        tokio::spawn(async move {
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
                instance.clone(),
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
                .filter(|(_, registered)| registered.instance.expires_at <= current_time)
                .map(|(key, _)| key.clone())
                .collect();

            for key in expired_keys {
                if let Some(registered) = prefill.remove(&key) {
                    info!(
                        "🔴Remove Prefill [HTTP:{}, ZMQ:{}, expired]",
                        key, registered.instance.zmq_address
                    );
                }
            }
        }

        // Clean decode instances
        {
            let mut decode = decode_instances.lock().unwrap();
            let expired_keys: Vec<_> = decode
                .iter()
                .filter(|(_, registered)| registered.instance.expires_at <= current_time)
                .map(|(key, _)| key.clone())
                .collect();

            for key in expired_keys {
                if let Some(registered) = decode.remove(&key) {
                    info!(
                        "🔴Remove Decode [HTTP:{}, ZMQ:{}, expired]",
                        key, registered.instance.zmq_address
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
            .map(|registered| {
                (
                    registered.instance.tp_size,
                    registered.instance.dp_size.unwrap_or(1),
                )
            })
            .unwrap_or((1, 1))
    }

    /// Snapshot all registered endpoints and their optional DP sizes under a
    /// single registry lock for request-path candidate construction.
    pub fn get_instance_snapshots(
        &self,
        service_type: ServiceType,
    ) -> Vec<(String, String, Option<usize>)> {
        self.snapshots(service_type, |registered| {
            registered.instance.zmq_address.clone()
        })
    }

    /// The same endpoints with their registration generation.
    pub(super) fn generations(&self, service_type: ServiceType) -> Vec<Snapshot<u64>> {
        self.snapshots(service_type, |registered| registered.generation)
    }

    pub(super) fn registrations(&self, role: ServiceType) -> Vec<Snapshot<Weak<[u8]>>> {
        self.snapshots(role, |registered| Arc::downgrade(&registered.sender))
    }

    fn snapshots<T>(
        &self,
        service_type: ServiceType,
        value: impl Fn(&RegisteredInstance) -> T,
    ) -> Vec<Snapshot<T>> {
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
            .filter(|(_, registered)| registered.instance.expires_at > now)
            .map(|(http, registered)| {
                (http.clone(), value(registered), registered.instance.dp_size)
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
        guard
            .get(http_address)
            .and_then(|registered| registered.instance.dp_size)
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

    /// Leave the entry in the map with a deadline in the past, the way a
    /// registration can arrive after expiry and before cleanup.
    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn expire_registration_for_test(
        &self,
        http_address: &str,
        service_type: ServiceType,
    ) {
        let instances = match service_type {
            ServiceType::Prefill => &self.prefill_instances,
            ServiceType::Decode => &self.decode_instances,
        };
        if let Some(registered) = instances.lock().unwrap().get_mut(http_address) {
            registered.instance.expires_at = 0;
        }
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
            .map(|registered| registered.instance.zmq_address.clone())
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

    #[tokio::test]
    async fn wildcard_discovery_listener_owns_its_port_on_return() {
        let mut registry = ServiceRegistry::new();
        registry
            .start_listener("127.0.0.1:*", KvConnector::Nixl)
            .await
            .unwrap();
        let address = registry
            .bound_endpoint
            .as_deref()
            .unwrap()
            .strip_prefix("tcp://")
            .unwrap();
        let error = std::net::TcpListener::bind(address).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::AddrInUse);
    }

    #[tokio::test]
    async fn discovery_rejects_a_null_byte_before_binding() {
        let mut registry = ServiceRegistry::new();
        let error = registry
            .start_listener("127.0.0.1:\0", KvConnector::Nixl)
            .await
            .unwrap_err();
        assert!(error.contains("null byte"), "{error}");
        assert!(registry.bound_endpoint.is_none());
    }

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
            registry.generations(ServiceType::Decode)[0].1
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
        registry.expire_registration_for_test(addr, ServiceType::Decode);
        assert!(registry.generations(ServiceType::Decode).is_empty());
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
        let first = registry.generations(ServiceType::Prefill)[0].1;
        registry.register_service(
            "10.0.0.1:8001".to_string(),
            String::new(),
            ServiceType::Prefill,
        );
        let heartbeat = registry.generations(ServiceType::Prefill)[0].1;
        assert_eq!(heartbeat, first);

        registry.drop_registration_for_test("10.0.0.1:8001", ServiceType::Prefill);
        registry.register_service(
            "10.0.0.1:8001".to_string(),
            String::new(),
            ServiceType::Prefill,
        );
        let replaced = registry.generations(ServiceType::Prefill)[0].1;
        assert_ne!(replaced, first);
    }

    #[test]
    fn reregister_after_expiry_before_cleanup_changes_generation() {
        let registry = ServiceRegistry::new();
        registry.register_service(
            "10.0.0.1:8001".to_string(),
            String::new(),
            ServiceType::Prefill,
        );
        let first = registry.generations(ServiceType::Prefill)[0].1;
        registry.expire_registration_for_test("10.0.0.1:8001", ServiceType::Prefill);
        registry.register_service(
            "10.0.0.1:8001".to_string(),
            String::new(),
            ServiceType::Prefill,
        );
        let replaced = registry.generations(ServiceType::Prefill)[0].1;
        assert_ne!(replaced, first);
    }
}
