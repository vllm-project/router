//! A capability check is valid only on the TCP connection that answered it.
//! Ordinary traffic keeps Tonic's reconnecting channel. For constrained chat,
//! a stale preflight (including one held across Prefill) must fail closed.

use std::io;
use std::pin::Pin;
use std::sync::{Arc, Weak};
use std::task::{Context, Poll};
use std::time::Duration;

use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
};
use dashmap::DashMap;
use hyper_util::{client::legacy::connect::HttpConnector, rt::TokioIo};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::sync::OnceCell;
use tokio::time::timeout;
use tonic::{metadata::AsciiMetadataValue, transport::Channel};
use tower::Service;

use super::{
    grpc_status_code, set_bearer_metadata, ChatCapabilityMismatch, ControlClient, PreparedRequest,
};
use crate::backend::pb::{GetModelInfoRequest, GetServerInfoRequest};

#[derive(Default)]
pub(super) struct GatedChannels {
    connections: DashMap<String, Arc<OnceCell<Connection>>>,
}

impl GatedChannels {
    pub(super) fn remove(&self, uri: &str) {
        self.connections.remove(uri);
    }

    pub(super) async fn checked(
        &self,
        uri: String,
        request: &PreparedRequest,
        limit: Duration,
        executor: super::ChannelTaskExecutor,
        authorization: Option<&AsciiMetadataValue>,
    ) -> Result<Channel, Response> {
        // Publish the slot, never an async result. Removal during connect or
        // probe cannot repopulate the cache with an old worker's answers.
        let slot = {
            let mut entry = self.connections.entry(uri.clone()).or_default();
            if entry
                .get()
                .is_some_and(|conn| conn.socket.strong_count() == 0)
            {
                *entry = Arc::default();
            }
            entry.clone()
        };
        // Bound the wait for the initializer as well as the I/O. Otherwise
        // concurrent callers could queue behind multiple failed attempts.
        let conn = timeout(
            limit,
            slot.get_or_try_init(|| Connection::open(&uri, limit, executor)),
        )
        .await
        .map_err(|_| timed_out("connect"))?
        .map_err(|e| {
            (StatusCode::BAD_GATEWAY, format!("grpc connect {uri}: {e}")).into_response()
        })?;
        conn.check(request, limit, authorization).await?;
        Ok(conn.channel.clone())
    }
}

// A worker declaration is stable for the socket, including a missing or
// incompatible version. A failed RPC tells us nothing about that declaration.
enum SchemaSupport {
    Supported,
    Incompatible(String),
}

struct Connection {
    channel: Channel,
    socket: Weak<()>,
    schema: OnceCell<SchemaSupport>,
    parser: OnceCell<String>,
}

impl Connection {
    async fn open(
        uri: &str,
        timeout: Duration,
        executor: super::ChannelTaskExecutor,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let lifetime = Arc::new(());
        let socket = Arc::downgrade(&lifetime);
        let mut first = Some(lifetime);
        let mut http = HttpConnector::new();
        http.set_nodelay(true);
        // Tonic calls the connector again on reconnect. Never send Generate
        // over a replacement socket without a fresh preflight.
        let connector = tower::service_fn(move |uri| {
            let token = first.take();
            let connect = http.call(uri);
            async move {
                let lifetime = token.ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::NotConnected,
                        "constrained chat connection closed",
                    )
                })?;
                let stream = connect.await.map_err(io::Error::other)?.into_inner();
                Ok::<_, io::Error>(TokioIo::new(TrackedSocket {
                    stream,
                    _lifetime: lifetime,
                }))
            }
        });
        let channel = Channel::from_shared(uri.to_owned())?
            .executor(executor)
            .connect_timeout(timeout)
            .connect_with_connector(connector)
            .await?;
        Ok(Self {
            channel,
            socket,
            schema: OnceCell::new(),
            parser: OnceCell::new(),
        })
    }

    async fn check(
        &self,
        request: &PreparedRequest,
        limit: Duration,
        authorization: Option<&AsciiMetadataValue>,
    ) -> Result<(), Response> {
        let Some(gate) = &request.handle.engine_reasoning_gate else {
            return Ok(());
        };
        let schema = timeout(
            limit,
            self.schema
                .get_or_try_init(|| self.schema_support(authorization)),
        )
        .await
        .map_err(|_| timed_out("GetServerInfo"))??;
        if let SchemaSupport::Incompatible(version) = schema {
            return Err(mismatch(format!(
                "constrained gRPC chat requires worker schema >=0.6.0; GetServerInfo reports {version:?}"
            )));
        }
        if gate.reasoning_ended == Some(true) {
            return Ok(());
        }
        let Some(expected) = request.handle.reasoning_parser_name() else {
            return Err(mismatch(
                "no local reasoning parser for constrained chat".into(),
            ));
        };
        // Cache the worker's declaration. Compare it to each request's parser.
        let parser = timeout(
            limit,
            self.parser
                .get_or_try_init(|| self.parser_name(authorization)),
        )
        .await
        .map_err(|_| timed_out("GetModelInfo"))??;
        if parser != expected {
            return Err(mismatch(format!(
                "constrained gRPC chat requires reasoning parser {expected:?}, worker reports {parser:?}"
            )));
        }
        Ok(())
    }

    async fn schema_support(
        &self,
        authorization: Option<&AsciiMetadataValue>,
    ) -> Result<SchemaSupport, Response> {
        let mut request = tonic::Request::new(GetServerInfoRequest {});
        set_bearer_metadata(&mut request, authorization.cloned());
        let info = ControlClient::new(self.channel.clone())
            .get_server_info(request)
            .await
            .map_err(|e| {
                (grpc_status_code(&e), format!("gRPC GetServerInfo: {e}")).into_response()
            })?
            .into_inner();
        if semver::Version::parse(&info.proto_version)
            .is_ok_and(|version| version >= semver::Version::new(0, 6, 0))
        {
            Ok(SchemaSupport::Supported)
        } else {
            Ok(SchemaSupport::Incompatible(info.proto_version))
        }
    }

    async fn parser_name(
        &self,
        authorization: Option<&AsciiMetadataValue>,
    ) -> Result<String, Response> {
        let mut request = tonic::Request::new(GetModelInfoRequest {});
        set_bearer_metadata(&mut request, authorization.cloned());
        ControlClient::new(self.channel.clone())
            .get_model_info(request)
            .await
            .map(|reply| reply.into_inner().reasoning_parser)
            .map_err(|e| (grpc_status_code(&e), format!("gRPC GetModelInfo: {e}")).into_response())
    }
}

fn timed_out(operation: &str) -> Response {
    (
        StatusCode::GATEWAY_TIMEOUT,
        format!("gRPC {operation} timed out while checking constrained chat support"),
    )
        .into_response()
}

fn mismatch(reason: String) -> Response {
    (
        StatusCode::BAD_GATEWAY,
        axum::Extension(ChatCapabilityMismatch),
        reason,
    )
        .into_response()
}

// Only the transport owns a strong reference. A cached Channel or a clone
// in an in-flight pair must not keep the connection marked live.
struct TrackedSocket {
    stream: tokio::net::TcpStream,
    _lifetime: Arc<()>,
}

impl AsyncRead for TrackedSocket {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_read(cx, buf)
    }
}

impl AsyncWrite for TrackedSocket {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.stream).poll_write(cx, buf)
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_flush(cx)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_shutdown(cx)
    }
}
