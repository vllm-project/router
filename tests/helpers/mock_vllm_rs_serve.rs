//! Standalone CPU worker for the L1 on/off performance harness.
//! Reuses the same gRPC implementation as the Router integration tests.
//!
//! Extra flags are opt-in. With none of them set, this binary behaves as the
//! L1 harness expects: engine 0.30.0, no capture file, stock Generate reply.

#[path = "../rust/common/mock_vllm_rs.rs"]
mod mock;

use clap::Parser;
use mock::{EpdMockRole, MockVllmRs};
use std::net::SocketAddr;
use std::num::NonZeroU32;
use std::path::PathBuf;
use tonic::transport::Server;
use vllm_router_rs::backend::pb::{
    control_server::ControlServer, inference_server::InferenceServer,
};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "127.0.0.1:50051")]
    listen: SocketAddr,
    #[arg(long, default_value = "mock-model")]
    served_model_name: String,
    #[arg(long, default_value = "64")]
    output_tokens: NonZeroU32,
    /// encoder | pd | prefill | decode. Unset keeps the L1 reply.
    #[arg(long)]
    role: Option<String>,
    /// Override GetServerInfo.engine_version. Unset keeps 0.30.0.
    #[arg(long)]
    engine_version: Option<String>,
    /// Append one JSONL row per Generate.
    #[arg(long)]
    capture: Option<PathBuf>,
    /// Encoder: mark embeddings unavailable.
    #[arg(long)]
    unavailable: bool,
    /// Prefill / PD: omit KV transfer params.
    #[arg(long)]
    no_kv: bool,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let epd_role = match args.role.as_deref() {
        None => None,
        Some(role) => Some(
            EpdMockRole::parse(role)
                .ok_or_else(|| format!("unknown --role {role}; use encoder|pd|prefill|decode"))?,
        ),
    };
    let mut state = MockVllmRs {
        served_model_name: args.served_model_name,
        capture_limit: if args.capture.is_some() {
            usize::MAX
        } else {
            0
        },
        frames: Some(vec![
            ("x".into(), vec![7]);
            args.output_tokens.get() as usize
        ]),
        epd_role,
        epd_unavailable: args.unavailable,
        epd_no_kv: args.no_kv,
        capture_path: args.capture,
        ..Default::default()
    };
    if let Some(version) = args.engine_version {
        state.server_info.engine_version = version;
    }
    if epd_role.is_some() {
        state.frames = None;
        state.reply_text = "ok from mock".into();
    }
    let (reporter, health) = tonic_health::server::health_reporter();
    reporter.set_serving::<InferenceServer<MockVllmRs>>().await;
    reporter.set_serving::<ControlServer<MockVllmRs>>().await;
    eprintln!("CPU mock worker listening on {}", args.listen);
    Server::builder()
        .add_service(health)
        .add_service(InferenceServer::new(state.clone()))
        .add_service(ControlServer::new(state))
        .serve_with_shutdown(args.listen, async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
