//! Worker credentials and the gRPC destinations authorized to receive them.

use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;

use tonic::metadata::AsciiMetadataValue;

use super::{is_grpc_url, strip_dp_suffix};

#[derive(Clone, Default)]
pub(crate) struct WorkerAuth(Option<Arc<Credential>>);

/// Worker key kept in router state that can be safely included in `Debug` output.
#[derive(Clone)]
pub(crate) struct RedactedWorkerKey(String);

impl RedactedWorkerKey {
    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<String> for RedactedWorkerKey {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&str> for RedactedWorkerKey {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl fmt::Debug for RedactedWorkerKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[REDACTED]")
    }
}

struct Credential {
    key: Arc<str>,
    grpc_workers: HashSet<String>,
    grpc_bearer: Option<AsciiMetadataValue>,
}

impl fmt::Debug for WorkerAuth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkerAuth").finish_non_exhaustive()
    }
}

impl WorkerAuth {
    /// Only operator-configured gRPC transports receive the shared key. DP
    /// ranks use the same transport, and registration never extends this set.
    /// Sending a credential over plaintext gRPC also requires explicit opt-in.
    pub(crate) fn new<'a>(
        key: Option<&str>,
        configured_urls: impl Iterator<Item = &'a str>,
        allow_plaintext_grpc_worker_auth: bool,
    ) -> Result<Self, String> {
        let Some(key) = key else {
            return Ok(Self::default());
        };
        let grpc_workers: HashSet<_> = configured_urls
            .filter(|url| allow_plaintext_grpc_worker_auth && is_grpc_url(url))
            .map(|url| strip_dp_suffix(url).trim_end_matches('/').to_owned())
            .collect();
        let grpc_bearer = if grpc_workers.is_empty() {
            None
        } else {
            Some(bearer_metadata(key)?)
        };
        Ok(Self(Some(Arc::new(Credential {
            key: Arc::from(key),
            grpc_workers,
            grpc_bearer,
        }))))
    }

    pub(crate) fn key_for(&self, url: &str) -> Option<Arc<str>> {
        let credential = if is_grpc_url(url) {
            self.configured_grpc_credential(url)?
        } else {
            self.0.as_deref()?
        };
        Some(credential.key.clone())
    }

    pub(crate) fn grpc_key_for(&self, url: &str) -> Option<&str> {
        self.configured_grpc_credential(url)
            .map(|credential| credential.key.as_ref())
    }

    pub(super) fn grpc_bearer_for(&self, url: &str) -> Option<&AsciiMetadataValue> {
        self.configured_grpc_credential(url)?.grpc_bearer.as_ref()
    }

    fn configured_grpc_credential(&self, url: &str) -> Option<&Credential> {
        let credential = self.0.as_deref()?;
        credential
            .grpc_workers
            .contains(strip_dp_suffix(url).trim_end_matches('/'))
            .then_some(credential)
    }
}

fn bearer_metadata(key: &str) -> Result<AsciiMetadataValue, &'static str> {
    const INVALID: &str = "worker API key is invalid for ASCII gRPC authorization metadata";
    // HTTP/2 field values cannot end in whitespace. An empty key gives "Bearer ".
    if key.is_empty()
        || key.ends_with(' ')
        || !key.bytes().all(|byte| (0x20..=0x7e).contains(&byte))
    {
        return Err(INVALID);
    }
    let mut value: AsciiMetadataValue = format!("Bearer {key}").parse().map_err(|_| INVALID)?;
    value.set_sensitive(true);
    Ok(value)
}

pub(super) fn set_bearer_auth<T>(
    request: &mut tonic::Request<T>,
    key: Option<&str>,
) -> Result<(), &'static str> {
    set_bearer_metadata(request, key.map(bearer_metadata).transpose()?);
    Ok(())
}

/// Clone the prevalidated metadata for an RPC and its cancellation guard.
pub(super) fn set_bearer_metadata<T>(
    request: &mut tonic::Request<T>,
    bearer: Option<AsciiMetadataValue>,
) {
    if let Some(value) = bearer {
        request.metadata_mut().insert("authorization", value);
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn grpc_credentials_require_a_configured_transport_and_valid_metadata() {
        let url = "grpc://worker:50051";
        let disabled = WorkerAuth::new(Some("test-key"), [url].into_iter(), false).unwrap();
        assert!(disabled.key_for(url).is_none());
        assert!(disabled.grpc_bearer_for(url).is_none());
        assert_eq!(
            disabled.key_for("http://worker:8000").as_deref(),
            Some("test-key")
        );

        let anonymous = WorkerAuth::new(None, [url].into_iter(), true).unwrap();
        assert!(anonymous.key_for(url).is_none());
        assert!(anonymous.grpc_bearer_for(url).is_none());

        let auth = WorkerAuth::new(Some("test-key"), [url].into_iter(), true).unwrap();
        let mut request = tonic::Request::new(());
        set_bearer_auth(
            &mut request,
            auth.key_for("grpc://worker:50051@2").as_deref(),
        )
        .unwrap();
        assert!(request
            .metadata()
            .get("authorization")
            .unwrap()
            .is_sensitive());
        assert!(auth.key_for("grpc://worker:50052").is_none());
        let encoder = "grpc://encoder:50051";
        let with_encoder =
            WorkerAuth::new(Some("test-key"), [url, encoder].into_iter(), true).unwrap();
        assert_eq!(with_encoder.key_for(encoder).as_deref(), Some("test-key"));
        assert!(auth.key_for(encoder).is_none());
        for key in ["", "key ", "invalid\nkey", "non-ascii-ü", "bad\tkey"] {
            assert!(
                WorkerAuth::new(Some(key), [url].into_iter(), true).is_err(),
                "accepted invalid test key {key:?}"
            );
        }
    }
}
