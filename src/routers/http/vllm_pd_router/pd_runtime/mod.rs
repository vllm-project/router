//! Execution boundary for an admitted Program turn or native P/D request.
//! Only the caller may decline Program routing. Once a turn crosses this
//! boundary every exit is terminal, including a dropped execution future.
use super::*;
mod commit;
mod dispatch;
mod finish;
mod grpc;
mod native;
mod program;
use crate::program_core::ProgramTarget;
use crate::routers::http::program_adapter::ProgramCompletion;

pub(super) struct AuthorizedTurn<'a> {
    pub(super) runtime: &'a pd_program_adapter::PdProgramExecution,
    pub(super) completion: ProgramCompletion,
    pub(super) decode_targets: Vec<ProgramTarget>,
    pub(super) streaming: bool,
}

/// Cold HTTP prep shares the Program queue deadline until Prefill can start.
/// Decode-only completion batches skip the Prefill semaphore, so `permit` is
/// absent then; the deadline still covers Decode preparation.
pub(super) struct ProgramPrefill {
    permit: Option<OwnedSemaphorePermit>,
    deadline: tokio::time::Instant,
}

pub(super) enum PdStart<'a> {
    Http,
    Grpc {
        prepared: crate::backend::PreparedRequest,
        workers: GrpcPdWorkers,
        prompts: Arc<[Vec<u32>]>,
    },
    Program(AuthorizedTurn<'a>),
}

impl PdRuntime {
    pub(super) async fn execute(
        &self,
        request: Value,
        path: &str,
        headers: Option<&HeaderMap>,
        start: PdStart<'_>,
    ) -> Response {
        match start {
            PdStart::Http => self.native_http(request, path, headers).await,
            PdStart::Grpc {
                prepared,
                workers,
                prompts,
            } => {
                self.native_grpc(headers, request, path, prepared, workers, prompts)
                    .await
            }
            PdStart::Program(turn) => self.program(request, path, headers, turn).await,
        }
    }
}
