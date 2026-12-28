//! gRPC Control helpers for all-`grpc://` worker pools.
//!
//! vLLM Rust exposes model/server discovery through the Control service, while
//! OpenAI-compatible HTTP routes still need their own response shapes.

use std::collections::HashMap;
use std::sync::LazyLock;
use std::time::Duration;

use regex::Regex;
use serde_json::{json, Value};
use tonic::service::{interceptor::InterceptedService, Interceptor};
use tonic::transport::Channel;

pub use crate::kv_index::discovery::{
    get_grpc_kv_event_sources, GrpcKvEventSourcesResponse as KvEventSourcesResponse,
};

use super::detect::grpc_connect_uri;
use super::grpc::ChannelTaskExecutor;
use super::pb::{
    control_client::ControlClient, GetModelInfoRequest, GetServerInfoRequest, ModelInfo, ServerInfo,
};
use super::set_bearer_auth;

/// A Control-reported identity used by static P/D Program placement.
pub(crate) const PD_PROGRAM_MODEL_LABEL: &str = "pd_program_model_id";

pub(crate) async fn control_channel<'a>(
    worker_url: &str,
    api_key: Option<&'a str>,
    timeout: Duration,
) -> Result<InterceptedService<Channel, impl Interceptor + 'a>, String> {
    let uri = grpc_connect_uri(worker_url)?;
    let channel = Channel::from_shared(uri.clone())
        .map_err(|e| format!("invalid grpc uri {uri}: {e}"))?
        .connect_timeout(timeout)
        .timeout(timeout)
        .executor(ChannelTaskExecutor::default())
        .connect()
        .await
        .map_err(|e| format!("grpc control connect {uri}: {e}"))?;
    Ok(InterceptedService::new(
        channel,
        move |mut request: tonic::Request<()>| {
            set_bearer_auth(&mut request, api_key).map_err(tonic::Status::invalid_argument)?;
            Ok(request)
        },
    ))
}

pub async fn get_grpc_model_info(worker_url: &str, timeout: Duration) -> Result<ModelInfo, String> {
    get_grpc_model_info_with_auth(worker_url, None, timeout).await
}

pub(crate) async fn get_grpc_model_info_with_auth(
    worker_url: &str,
    api_key: Option<&str>,
    timeout: Duration,
) -> Result<ModelInfo, String> {
    let uri = grpc_connect_uri(worker_url)?;
    let mut client = ControlClient::new(control_channel(worker_url, api_key, timeout).await?);
    tokio::time::timeout(timeout, client.get_model_info(GetModelInfoRequest {}))
        .await
        .map_err(|_| format!("grpc GetModelInfo timeout {uri}"))?
        .map_err(|e| format!("grpc GetModelInfo {uri}: {e}"))
        .map(|response| response.into_inner())
}

pub async fn get_grpc_server_info(
    worker_url: &str,
    timeout: Duration,
) -> Result<ServerInfo, String> {
    get_grpc_server_info_with_auth(worker_url, None, timeout).await
}

pub(crate) async fn get_grpc_server_info_with_auth(
    worker_url: &str,
    api_key: Option<&str>,
    timeout: Duration,
) -> Result<ServerInfo, String> {
    let uri = grpc_connect_uri(worker_url)?;
    let mut client = ControlClient::new(control_channel(worker_url, api_key, timeout).await?);
    tokio::time::timeout(timeout, client.get_server_info(GetServerInfoRequest {}))
        .await
        .map_err(|_| format!("grpc GetServerInfo timeout {uri}"))?
        .map_err(|e| format!("grpc GetServerInfo {uri}: {e}"))
        .map(|response| response.into_inner())
}

pub fn model_info_json(info: &ModelInfo) -> Value {
    json!({
        "model_id": info.model_id,
        "served_model_name": info.served_model_name,
        "served_model_aliases": info.served_model_aliases,
        "supports_text_input": info.supports_text_input,
        "supports_token_ids_input": info.supports_token_ids_input,
        "supports_lora": info.supports_lora,
        "supports_multimodal": info.supports_multimodal,
        "reasoning_parser": info.reasoning_parser,
        "tool_call_parser": info.tool_call_parser,
    })
}

/// Dotted `major.minor.patch` from a vLLM engine version string.
/// Values that are not a release, such as the test mock's `"mock"`, are `None`.
fn grpc_engine_release(version: &str) -> Option<(u64, u64, u64)> {
    let raw = version.trim().trim_start_matches(['v', 'V']);
    if !raw.starts_with(|c: char| c.is_ascii_digit()) {
        return None;
    }
    let mut numbers = raw
        .split(|c: char| !c.is_ascii_digit())
        .filter(|part| !part.is_empty())
        .map(|part| part.parse::<u64>().unwrap_or(0));
    Some((
        numbers.next().unwrap_or(0),
        numbers.next().unwrap_or(0),
        numbers.next().unwrap_or(0),
    ))
}

// Keep unrecognized builds distinct from known old releases. Native P/D
// only warns about old releases, but Program P/D requires a verified floor.
fn supports_grpc_kv_transfer(version: &str) -> Option<bool> {
    static RELEASE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)^v?(\d+)\.(\d+)\.(\d+)((?:a|b|rc|\.dev)\d+)?(?:\.post\d+(?:\.dev\d+)?)?(?:\+[a-z0-9._-]+)?$").unwrap()
    });
    let parts = RELEASE.captures(version.trim())?;
    let number = |i: usize| parts[i].parse::<u64>().ok();
    let release = (number(1)?, number(2)?, number(3)?);
    Some(release > (0, 30, 0) || (release == (0, 30, 0) && parts.get(4).is_none()))
}

/// True when `version` is a dotted release older than 0.30.0.
/// Values that are not a release, such as the test mock's `"mock"`, are false.
pub fn grpc_engine_version_older_than_0_30(version: &str) -> bool {
    grpc_engine_release(version).is_some_and(|release| release < (0, 30, 0))
}

/// True when `version` is a dotted release older than 0.36.0.
/// `PromptInfo.media` and `ResponseOptions.prompt_media` landed in that line.
/// Values that are not a release, such as the test mock's `"mock"`, are false.
pub fn grpc_engine_version_older_than_0_36(version: &str) -> bool {
    grpc_engine_release(version).is_some_and(|release| release < (0, 36, 0))
}

pub async fn warn_old_grpc_pd_workers<'a>(urls: impl IntoIterator<Item = &'a str>) {
    warn_old_grpc_pd_workers_with_auth(urls, &super::WorkerAuth::default()).await;
}

/// A healthy gRPC endpoint can still reject prepared token IDs or corrupt
/// connector metadata. Keep the served names from this same probe so every
/// registered rank can be checked against the requested model.
pub(crate) async fn validate_grpc_program_worker(
    url: &str,
    api_key: Option<&str>,
    dp_size: usize,
) -> Result<HashMap<String, String>, String> {
    let timeout = Duration::from_secs(2);
    let (model, server) = tokio::try_join!(
        get_grpc_model_info_with_auth(url, api_key, timeout),
        get_grpc_server_info_with_auth(url, api_key, timeout),
    )
    .map_err(|error| format!("cannot validate gRPC Program worker {url}: {error}"))?;
    if let Some(dp) = server.parallelism {
        let size = dp.data_parallel_size as usize;
        let pinned = super::parse_dp_rank(url);
        // Without a rank the engine can balance onto a different rank than
        // the one whose metrics and capacity the Router accounts for.
        if size > 1 && dp_size == 1 && pinned.is_none() {
            return Err(format!(
                "Worker {url} is unpinned with DP size {size}. Specify @rank or configure DP expansion"
            ));
        }
        let rank = pinned.map_or(dp_size.saturating_sub(1), |r| r as usize);
        if size > 0 && rank >= size {
            return Err(format!(
                "Worker {url} has rank {rank} outside DP size {size}"
            ));
        }
    }
    if !model.supports_token_ids_input {
        return Err(format!(
            "gRPC Program worker {url} does not support token IDs"
        ));
    }
    if supports_grpc_kv_transfer(&server.engine_version) != Some(true) {
        return Err(format!(
            "gRPC Program worker {url} requires vLLM 0.30.0 or newer for KV transfer"
        ));
    }
    let primary = served_model_name(&model).to_owned();
    let aliases = model.served_model_aliases;
    if primary.trim().is_empty() || primary == crate::core::worker::UNLABELED_WORKER_MODEL_ID {
        return Err(format!(
            "gRPC Program worker {url} has no usable model name"
        ));
    }
    let mut labels = HashMap::from([(PD_PROGRAM_MODEL_LABEL.to_owned(), primary)]);
    if !aliases.is_empty() {
        // The shared worker label stores aliases as a comma-separated list.
        // Never turn a single reported name into two eligible models.
        if aliases.iter().any(|name| name.contains(',')) {
            return Err(format!(
                "gRPC Program worker {url} has a comma in a model alias"
            ));
        }
        labels.insert("served_model_aliases".to_string(), aliases.join(","));
    }
    Ok(labels)
}

/// Log when a gRPC P/D worker will abort every decode. Health checks pass on
/// vLLM 0.29.x; the float-port failure only shows up on the first request.
pub(crate) async fn warn_old_grpc_pd_workers_with_auth<'a>(
    urls: impl IntoIterator<Item = &'a str>,
    auth: &super::WorkerAuth,
) {
    for url in urls {
        if !crate::backend::is_grpc_url(url) {
            continue;
        }
        match get_grpc_server_info_with_auth(
            url,
            auth.key_for(url).as_deref(),
            Duration::from_secs(2),
        )
        .await
        {
            Ok(info) if grpc_engine_version_older_than_0_30(&info.engine_version) => {
                tracing::warn!(
                    worker = %url,
                    engine_version = %info.engine_version,
                    "gRPC P/D worker is older than vLLM 0.30.0; every decode aborts because connector ports and block ids arrive as floats. Upgrade the worker. Upgrading the router does not fix this."
                );
            }
            Ok(_) => {}
            Err(error) => {
                tracing::warn!(
                    worker = %url,
                    %error,
                    "could not read the gRPC P/D worker engine version"
                );
            }
        }
    }
}

/// Refuse `--epd-config` when a gRPC encoder or consumer cannot speak the
/// `PromptInfo.media` handoff. A v0.30 encoder returns no media features, the
/// router falls through to raw PD, and a Mooncake consumer then waits 60s for
/// a push that never arrives. Text-only serving does not use this path.
pub(crate) async fn refuse_grpc_epd_without_prompt_media<'a>(
    urls: impl IntoIterator<Item = &'a str>,
    auth: &super::WorkerAuth,
) -> Result<(), String> {
    for url in urls {
        if !crate::backend::is_grpc_url(url) {
            continue;
        }
        match get_grpc_server_info_with_auth(
            url,
            auth.key_for(url).as_deref(),
            Duration::from_secs(2),
        )
        .await
        {
            Ok(info) if info.engine_version == "mock" => {}
            Ok(info)
                if grpc_engine_release(&info.engine_version)
                    .is_some_and(|release| release >= (0, 36, 0)) => {}
            Ok(info) => {
                return Err(format!(
                    "Rust gRPC EPD with Prompt.Media needs vLLM 0.36.0 or later so the encoder can return PromptInfo.media and the consumer can accept ResponseOptions.prompt_media. {url} reports engine version {}. Start without --epd-config for text-only serving, or upgrade the worker.",
                    info.engine_version
                ));
            }
            Err(error) => {
                return Err(format!(
                    "Rust gRPC EPD with Prompt.Media could not read the engine version of {url}: {error}"
                ));
            }
        }
    }
    Ok(())
}

pub fn server_info_json(info: &ServerInfo) -> Value {
    json!({
        "engine_version": info.engine_version,
        "api_version": info.api_version,
        "instance_id": info.instance_id,
        "parallelism": info.parallelism.as_ref().map(|parallelism| json!({
            "tensor_parallel_size": parallelism.tensor_parallel_size,
            "pipeline_parallel_size": parallelism.pipeline_parallel_size,
            "data_parallel_size": parallelism.data_parallel_size,
            "data_parallel_rank": parallelism.data_parallel_rank,
            "decode_context_parallel_size": parallelism.decode_context_parallel_size,
            "world_size": parallelism.world_size,
        })),
        "max_model_len": info.max_model_len,
        "kv_block_size": info.kv_block_size,
        "total_kv_blocks": info.total_kv_blocks,
        "max_running_requests": info.max_running_requests,
        "max_batched_tokens": info.max_batched_tokens,
        "max_loras": info.max_loras,
        "effective_attention_block_size": info.effective_attention_block_size,
        "rl_capabilities": info.rl_capabilities.as_ref().map(|capabilities| json!({
            "weight_transfer_enabled": capabilities.weight_transfer_enabled,
            "weight_transfer_backend": capabilities.weight_transfer_backend,
            "sleep_mode_enabled": capabilities.sleep_mode_enabled,
            "draft_weight_updates_enabled": capabilities.draft_weight_updates_enabled,
        })),
    })
}

fn served_model_name(info: &ModelInfo) -> &str {
    if info.served_model_name.is_empty() {
        &info.model_id
    } else {
        &info.served_model_name
    }
}

pub fn openai_models_json(info: &ModelInfo) -> Value {
    let ids = std::iter::once(served_model_name(info))
        .chain(info.served_model_aliases.iter().map(String::as_str))
        .filter(|id| !id.is_empty());
    let data: Vec<_> = ids
        .map(|id| {
            json!({
                "id": id,
                "object": "model",
                "created": 0,
                "owned_by": "vllm",
            })
        })
        .collect();
    json!({
        "object": "list",
        "data": data,
    })
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::backend::pb::{ParallelismInfo, RlCapabilities};

    #[test]
    fn openai_models_uses_served_name_and_aliases() {
        let info = ModelInfo {
            model_id: "/models/qwen".to_string(),
            served_model_name: "qwen".to_string(),
            served_model_aliases: vec!["alias-a".to_string(), "alias-b".to_string()],
            ..Default::default()
        };

        let value = openai_models_json(&info);
        assert_eq!(value["object"], "list");
        assert_eq!(value["data"][0]["id"], "qwen");
        assert_eq!(value["data"][1]["id"], "alias-a");
        assert_eq!(value["data"][2]["id"], "alias-b");
        assert_eq!(value["data"][0]["object"], "model");
    }

    #[test]
    fn openai_models_falls_back_to_model_id_when_served_name_empty() {
        let info = ModelInfo {
            model_id: "/models/qwen".to_string(),
            served_model_name: String::new(),
            ..Default::default()
        };

        let value = openai_models_json(&info);
        assert_eq!(value["data"][0]["id"], "/models/qwen");
    }

    #[test]
    fn raw_control_json_preserves_discovery_fields() {
        let model = ModelInfo {
            model_id: "model-id".to_string(),
            supports_text_input: true,
            supports_token_ids_input: true,
            supports_lora: true,
            supports_multimodal: false,
            reasoning_parser: "r".to_string(),
            tool_call_parser: "t".to_string(),
            ..Default::default()
        };
        let model_json = model_info_json(&model);
        assert_eq!(model_json["model_id"], "model-id");
        assert_eq!(model_json["supports_token_ids_input"], true);
        assert_eq!(model_json["tool_call_parser"], "t");

        let server = ServerInfo {
            engine_version: "0.29.0".to_string(),
            api_version: "0.2".to_string(),
            parallelism: Some(ParallelismInfo {
                tensor_parallel_size: 2,
                world_size: 2,
                ..Default::default()
            }),
            rl_capabilities: Some(RlCapabilities {
                sleep_mode_enabled: true,
                ..Default::default()
            }),
            max_model_len: 4096,
            effective_attention_block_size: Some(128),
            ..Default::default()
        };
        let server_json = server_info_json(&server);
        assert_eq!(server_json["engine_version"], "0.29.0");
        assert_eq!(server_json["parallelism"]["tensor_parallel_size"], 2);
        assert_eq!(server_json["rl_capabilities"]["sleep_mode_enabled"], true);
        assert_eq!(server_json["effective_attention_block_size"], 128);
    }

    #[test]
    fn old_grpc_engine_versions_are_the_ones_before_0_30() {
        assert!(grpc_engine_version_older_than_0_30("0.29.0"));
        assert!(grpc_engine_version_older_than_0_30("v0.29.1"));
        assert!(grpc_engine_version_older_than_0_30("0.29.0+cu129"));
        assert_eq!(supports_grpc_kv_transfer("0.30.0rc1"), Some(false));
        assert_eq!(supports_grpc_kv_transfer("0.30.0.dev1"), Some(false));
        assert_eq!(supports_grpc_kv_transfer("v0.30.0+cu129"), Some(true));
        assert_eq!(
            supports_grpc_kv_transfer("0.30.0.post1.dev2+gabc"),
            Some(true)
        );
        assert_eq!(supports_grpc_kv_transfer("vllm-0.29.0"), None);
        assert!(!grpc_engine_version_older_than_0_30("0.30.0"));
        assert!(!grpc_engine_version_older_than_0_30("0.32.0"));
        assert!(!grpc_engine_version_older_than_0_30("mock"));
        assert!(!grpc_engine_version_older_than_0_30(""));
    }

    #[test]
    fn grpc_epd_engine_versions_before_0_36_are_the_ones_without_prompt_media() {
        assert!(grpc_engine_version_older_than_0_36("0.30.0"));
        assert!(grpc_engine_version_older_than_0_36("v0.35.1"));
        assert!(grpc_engine_version_older_than_0_36("0.35.0+cu129"));
        assert!(!grpc_engine_version_older_than_0_36("0.36.0"));
        assert!(!grpc_engine_version_older_than_0_36("0.36.0rc0"));
        assert!(!grpc_engine_version_older_than_0_36("v0.36.0rc0"));
        assert!(!grpc_engine_version_older_than_0_36("mock"));
        assert!(!grpc_engine_version_older_than_0_36(""));
    }
}
