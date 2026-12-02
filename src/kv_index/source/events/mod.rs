//! KV event ingestion for vLLM workers and Mooncake Store.
//!
//! The `wire`, `decode`, and `apply` modules handle the vLLM worker protocol.

pub(crate) const MAX_KV_EVENT_BYTES: usize = 64 * 1024 * 1024;

pub(crate) mod apply;
pub(crate) mod decode;
pub(crate) mod event_stream;
mod live_event_buffer;
pub(in crate::kv_index) mod mooncake_store;
pub mod subscriber;
pub(crate) mod transport;
pub(crate) mod validate;
pub mod wire;
