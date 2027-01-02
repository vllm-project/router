//! Standalone CPU worker for the L1 on/off performance harness.
//! Reuses the same gRPC implementation as the Router integration tests.

#[path = "../rust/common/mock_vllm_rs.rs"]
mod mock;

use clap::Parser;
use mock::MockVllmRs;
use std::net::SocketAddr;
use std::num::NonZeroU32;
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
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let state = MockVllmRs {
        served_model_name: args.served_model_name,
        capture_limit: 0,
        frames: Some(vec![
            ("x".into(), vec![7]);
            args.output_tokens.get() as usize
        ]),
        ..Default::default()
    };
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
