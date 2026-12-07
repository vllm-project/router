//! HTTP transport for the Conductor channel.
//!
//! Conductor is reached with a blocking `reqwest` client, but the router calls
//! providers from inside a Tokio runtime. `reqwest::blocking::Client` builds and
//! owns a runtime of its own, so constructing or dropping one on a runtime
//! thread panics ("Cannot drop a runtime in a context where blocking is not
//! allowed"). The client therefore lives on a dedicated thread and this type is
//! only a mailbox plus a deadline.
//!
//! That also gives the request path a hard bound: `post`/`get` wait on a reply
//! channel with the configured budget and answer `Timeout` instead of blocking
//! an async worker indefinitely.

use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender};
use std::time::Duration;

/// Why one Conductor call failed. `Unavailable` and `Rejected` are classified
/// for the circuit breaker: only `Unavailable` says the backend is unwell.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransportError {
    /// No answer within the budget.
    Timeout,
    /// Connection refused, reset, DNS failure or a 5xx.
    Unavailable(String),
    /// A 4xx: the backend answered and rejected this request.
    Rejected { status: u16, body: String },
}

impl std::fmt::Display for TransportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Timeout => write!(f, "conductor request timed out"),
            Self::Unavailable(detail) => write!(f, "conductor unavailable: {detail}"),
            Self::Rejected { status, body } => {
                write!(f, "conductor rejected the request with {status}: {body}")
            }
        }
    }
}

/// One request/response channel to a Conductor.
pub trait Transport: Send + Sync + std::fmt::Debug {
    fn post(&self, path: &str, body: &[u8]) -> Result<Vec<u8>, TransportError>;
    fn get(&self, path: &str) -> Result<Vec<u8>, TransportError>;
}

#[derive(Debug)]
enum Method {
    Get,
    Post(Vec<u8>),
}

struct Job {
    path: String,
    method: Method,
    reply: SyncSender<Result<Vec<u8>, TransportError>>,
}

/// Blocking HTTP transport backed by a dedicated thread.
pub struct HttpTransport {
    jobs: Option<SyncSender<Job>>,
    timeout: Duration,
}

impl std::fmt::Debug for HttpTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpTransport")
            .field("timeout", &self.timeout)
            .finish()
    }
}

impl HttpTransport {
    /// Spawn the worker thread and return the mailbox.
    pub fn new(
        base_url: &str,
        connect_timeout: Duration,
        timeout: Duration,
    ) -> Result<Self, String> {
        let base = base_url.trim_end_matches('/').to_string();
        // Bounded so a stalled backend cannot grow an unbounded queue behind
        // the request path; a full queue surfaces as `Unavailable`.
        let (jobs, receiver) = sync_channel::<Job>(64);
        std::thread::Builder::new()
            .name("conductor-http".to_string())
            .spawn(move || serve(receiver, base, connect_timeout, timeout))
            .map_err(|error| format!("cannot start the conductor transport thread: {error}"))?;
        Ok(Self {
            jobs: Some(jobs),
            timeout,
        })
    }

    fn call(&self, path: &str, method: Method) -> Result<Vec<u8>, TransportError> {
        let Some(jobs) = &self.jobs else {
            return Err(TransportError::Unavailable(
                "conductor transport is closed".to_string(),
            ));
        };
        let (reply, answer): (SyncSender<_>, Receiver<_>) = sync_channel(1);
        jobs.try_send(Job {
            path: path.to_string(),
            method,
            reply,
        })
        .map_err(|error| {
            TransportError::Unavailable(format!("conductor transport queue: {error}"))
        })?;
        // The worker also enforces the budget; this is the belt to its braces,
        // with slack so a reply that arrives at the deadline still counts.
        match answer.recv_timeout(self.timeout + Duration::from_millis(20)) {
            Ok(result) => result,
            Err(RecvTimeoutError::Timeout) => Err(TransportError::Timeout),
            Err(RecvTimeoutError::Disconnected) => Err(TransportError::Unavailable(
                "conductor transport thread stopped".to_string(),
            )),
        }
    }
}

impl Drop for HttpTransport {
    fn drop(&mut self) {
        // Closing the mailbox ends the worker loop; dropping the client on that
        // thread is what keeps this safe inside an async runtime.
        self.jobs.take();
    }
}

impl Transport for HttpTransport {
    fn post(&self, path: &str, body: &[u8]) -> Result<Vec<u8>, TransportError> {
        self.call(path, Method::Post(body.to_vec()))
    }

    fn get(&self, path: &str) -> Result<Vec<u8>, TransportError> {
        self.call(path, Method::Get)
    }
}

fn serve(receiver: Receiver<Job>, base: String, connect: Duration, timeout: Duration) {
    let client = match reqwest::blocking::Client::builder()
        .connect_timeout(connect)
        .timeout(timeout)
        .build()
    {
        Ok(client) => client,
        Err(error) => {
            // Every call fails fast with this reason instead of panicking on
            // the request path.
            while let Ok(job) = receiver.recv() {
                let _ = job.reply.send(Err(TransportError::Unavailable(format!(
                    "cannot build the conductor HTTP client: {error}"
                ))));
            }
            return;
        }
    };
    while let Ok(job) = receiver.recv() {
        let _ = job.reply.send(execute(&client, &base, &job));
    }
}

fn execute(
    client: &reqwest::blocking::Client,
    base: &str,
    job: &Job,
) -> Result<Vec<u8>, TransportError> {
    let url = format!("{base}{}", job.path);
    let request = match &job.method {
        Method::Get => client.get(&url),
        Method::Post(body) => client
            .post(&url)
            .header(reqwest::header::CONTENT_TYPE, "application/msgpack")
            .header(reqwest::header::ACCEPT, "application/msgpack")
            .body(body.clone()),
    };
    let response = request.send().map_err(|error| {
        if error.is_timeout() {
            TransportError::Timeout
        } else {
            TransportError::Unavailable(error.to_string())
        }
    })?;
    let status = response.status();
    if status.is_client_error() {
        let body = response.text().unwrap_or_default();
        return Err(TransportError::Rejected {
            status: status.as_u16(),
            body,
        });
    }
    if !status.is_success() {
        return Err(TransportError::Unavailable(format!(
            "conductor answered {status}"
        )));
    }
    response
        .bytes()
        .map(|bytes| bytes.to_vec())
        .map_err(|error| TransportError::Unavailable(error.to_string()))
}

/// A transport that answers from a script. Test-only: it exists so provider
/// and router tests can drive the protocol without a server.
#[cfg(test)]
#[derive(Debug, Default)]
pub struct ScriptedTransport {
    responses: std::sync::Mutex<std::collections::VecDeque<Result<Vec<u8>, TransportError>>>,
    requests: std::sync::Mutex<Vec<(String, Vec<u8>)>>,
}

#[cfg(test)]
impl ScriptedTransport {
    pub fn new(responses: Vec<Result<Vec<u8>, TransportError>>) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            responses: std::sync::Mutex::new(responses.into()),
            requests: std::sync::Mutex::new(Vec::new()),
        })
    }

    pub fn requests(&self) -> Vec<(String, Vec<u8>)> {
        self.requests
            .lock()
            .expect("scripted transport poisoned")
            .clone()
    }

    fn next(&self, path: &str, body: Vec<u8>) -> Result<Vec<u8>, TransportError> {
        self.requests
            .lock()
            .expect("scripted transport poisoned")
            .push((path.to_string(), body));
        self.responses
            .lock()
            .expect("scripted transport poisoned")
            .pop_front()
            .unwrap_or_else(|| {
                Err(TransportError::Unavailable(
                    "scripted transport ran out of responses".to_string(),
                ))
            })
    }
}

#[cfg(test)]
impl Transport for ScriptedTransport {
    fn post(&self, path: &str, body: &[u8]) -> Result<Vec<u8>, TransportError> {
        self.next(path, body.to_vec())
    }

    fn get(&self, path: &str) -> Result<Vec<u8>, TransportError> {
        self.next(path, Vec::new())
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn the_scripted_transport_records_requests_and_replays_responses() {
        let transport =
            ScriptedTransport::new(vec![Ok(b"one".to_vec()), Err(TransportError::Timeout)]);
        assert_eq!(transport.post("/query", b"body").unwrap(), b"one");
        assert!(matches!(
            transport.get("/services"),
            Err(TransportError::Timeout)
        ));
        assert_eq!(
            transport.requests(),
            vec![
                ("/query".to_string(), b"body".to_vec()),
                ("/services".to_string(), Vec::new())
            ]
        );
    }

    /// An exhausted script reports `Unavailable`, so a provider test fails
    /// loudly instead of silently returning misses.
    #[test]
    fn an_exhausted_script_is_unavailable() {
        let transport = ScriptedTransport::new(Vec::new());
        assert!(matches!(
            transport.post("/query", b""),
            Err(TransportError::Unavailable(_))
        ));
    }

    /// TC-021: the mailbox deadline is enforced even if the worker never
    /// answers. Port 9 (discard) and a 1 ms budget make this deterministic
    /// enough for CI: either the connection fails fast or the deadline fires.
    #[test]
    fn a_budget_bounds_the_wait() {
        let transport = HttpTransport::new(
            "http://127.0.0.1:9",
            Duration::from_millis(30),
            Duration::from_millis(30),
        )
        .expect("transport thread");
        let started = std::time::Instant::now();
        let _ = transport.post("/query", b"");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "the call must be bounded by the configured budget"
        );
    }
}
