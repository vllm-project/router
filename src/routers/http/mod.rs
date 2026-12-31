//! HTTP router implementations

mod completion_output;
pub(super) mod completion_route;
mod discovered_workers;
pub mod dp_utils;
mod epd;
mod kv_aware_history;
pub mod logprobs_merge;
pub mod openai_router;
mod pd_kv_state;
mod pd_profiling;
mod pd_program_adapter;
mod pd_request_error;
mod pd_request_gate;
pub mod pd_router;
pub mod pd_types;
mod pd_warm_remote;
mod producer_stream;
mod program_adapter;
pub(crate) mod request_metrics;
mod response_usage;
pub mod router;
mod sse;
mod usage_merge;
mod usage_stream;
pub mod vllm_pd_router;
pub mod vllm_service_discovery;
mod worker_load;
