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
/// The permit is shared so every dispatch exit releases it exactly once, after
/// the Prefill body (including a cold error body) is no longer in flight.
#[derive(Clone)]
pub(super) struct ProgramPrefill {
    permit: Arc<parking_lot::Mutex<Option<OwnedSemaphorePermit>>>,
    deadline: tokio::time::Instant,
}

impl ProgramPrefill {
    pub(super) fn new(permit: OwnedSemaphorePermit, deadline: tokio::time::Instant) -> Self {
        Self {
            permit: Arc::new(parking_lot::Mutex::new(Some(permit))),
            deadline,
        }
    }

    /// Release P capacity once the Prefill body is done. Other clones can no
    /// longer keep the slot alive after this call.
    pub(super) fn release(&self) {
        let _ = self.permit.lock().take();
    }
}

pub(super) enum PdStart<'a> {
    Http,
    Grpc {
        prepared: crate::backend::PreparedRequest,
        workers: GrpcPdWorkers,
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
            PdStart::Grpc { prepared, workers } => {
                self.native_grpc(headers, request, path, prepared, workers)
                    .await
            }
            PdStart::Program(turn) => self.program(request, path, headers, turn).await,
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[tokio::test]
    async fn program_prefill_permit_stays_held_through_clones_until_released() {
        let gate = Arc::new(tokio::sync::Semaphore::new(1));
        let program = ProgramPrefill::new(
            gate.clone().acquire_owned().await.unwrap(),
            tokio::time::Instant::now(),
        );
        let copy = program.clone();
        assert_eq!(gate.available_permits(), 0);
        drop(program);
        assert_eq!(gate.available_permits(), 0, "a clone still owns the slot");
        copy.release();
        assert_eq!(gate.available_permits(), 1);
        copy.release();
        assert_eq!(gate.available_permits(), 1);
    }
}
