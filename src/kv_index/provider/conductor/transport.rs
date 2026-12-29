//! HTTP transport for the Conductor channel.
//!
//! Conductor is reached with a blocking `reqwest` client, but the router calls
//! providers from inside a Tokio runtime. `reqwest::blocking::Client` builds and
//! owns a runtime of its own, so constructing or dropping one on a runtime
//! thread panics ("Cannot drop a runtime in a context where blocking is not
//! allowed"). Clients therefore live on dedicated worker threads and this type
//! is only a mailbox plus a deadline.
//!
//! A small pool keeps one slow call from serialising every other call, and the
//! deadline is carried into the worker: a job whose caller already gave up is
//! not executed, and a saturated local mailbox is reported as `Overloaded`
//! rather than as backend ill-health.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// One blocked worker thread per mailbox. Four saturated under 20 ms injected
/// Conductor latency; eight keeps a slow `/register` from serialising every
/// `/query` without turning a stalled backend into an unbounded thread count.
const WORKER_THREADS: usize = 8;
/// Bounded so a stalled backend cannot grow an unbounded queue behind the
/// request path; a full queue surfaces as `Overloaded`.
const QUEUE_CAPACITY: usize = 64;

/// Why one Conductor call failed. Only `Unavailable` says the backend is
/// unwell; `Rejected` and a saturated local mailbox are deterministic for the
/// caller and must not open the circuit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransportError {
    /// No answer within the budget, after the call started.
    Timeout,
    /// The local mailbox was full or the job expired before it started. The
    /// backend was never asked, so this is not a health signal.
    Overloaded,
    /// Connection refused, reset, DNS failure or a 5xx.
    Unavailable(String),
    /// A 4xx: the backend answered and rejected this request.
    Rejected { status: u16, body: String },
}

impl std::fmt::Display for TransportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Timeout => write!(f, "conductor request timed out"),
            Self::Overloaded => write!(f, "conductor transport is saturated"),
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

    /// `post` bounded by a per-call budget. Test transports that answer
    /// immediately need not override it.
    fn post_within(
        &self,
        path: &str,
        body: &[u8],
        timeout: Duration,
    ) -> Result<Vec<u8>, TransportError> {
        let _ = timeout;
        self.post(path, body)
    }

    /// `get` bounded by a per-call budget.
    fn get_within(&self, path: &str, timeout: Duration) -> Result<Vec<u8>, TransportError> {
        let _ = timeout;
        self.get(path)
    }
}

#[derive(Debug, Clone)]
enum Method {
    Get,
    Post(bytes::Bytes),
}

struct Job {
    path: String,
    method: Method,
    reply: SyncSender<Result<Vec<u8>, TransportError>>,
    /// Set by the worker right before it starts the HTTP request. A caller
    /// whose wait expires reads this to tell "backend slow" from "never
    /// started (queue saturation)".
    started: Arc<AtomicBool>,
    deadline: Instant,
}

/// Blocking HTTP transport backed by a small worker pool.
pub struct HttpTransport {
    jobs: Option<Vec<SyncSender<Job>>>,
    next: AtomicUsize,
    connect_timeout: Duration,
}

impl std::fmt::Debug for HttpTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpTransport")
            .field("connect_timeout", &self.connect_timeout)
            .finish()
    }
}

fn mailbox_order(start: usize, len: usize) -> impl Iterator<Item = usize> {
    (0..len).map(move |attempt| (start + attempt) % len)
}

impl HttpTransport {
    /// Spawn the worker threads and return the mailbox.
    pub fn new(base_url: &str, connect_timeout: Duration) -> Result<Self, String> {
        let base = base_url.trim_end_matches('/').to_string();
        let mut jobs = Vec::with_capacity(WORKER_THREADS);
        for worker in 0..WORKER_THREADS {
            let (sender, receiver) = sync_channel::<Job>(QUEUE_CAPACITY);
            let base = base.clone();
            std::thread::Builder::new()
                .name(format!("conductor-http-{worker}"))
                .spawn(move || serve(receiver, base, connect_timeout))
                .map_err(|error| format!("cannot start the conductor transport thread: {error}"))?;
            jobs.push(sender);
        }
        Ok(Self {
            jobs: Some(jobs),
            next: AtomicUsize::new(0),
            connect_timeout,
        })
    }

    fn call(
        &self,
        path: &str,
        method: Method,
        timeout: Duration,
    ) -> Result<Vec<u8>, TransportError> {
        let Some(jobs) = &self.jobs else {
            return Err(TransportError::Unavailable(
                "conductor transport is closed".to_string(),
            ));
        };
        let (reply, answer): (SyncSender<_>, Receiver<_>) = sync_channel(1);
        let deadline = Instant::now() + timeout;
        let started = Arc::new(AtomicBool::new(false));
        let mut sent = false;
        let start = self.next.fetch_add(1, Ordering::Relaxed);
        for index in mailbox_order(start, jobs.len()) {
            let job = Job {
                path: path.to_string(),
                method: method.clone(),
                reply: reply.clone(),
                started: started.clone(),
                deadline,
            };
            match jobs[index].try_send(job) {
                Ok(()) => {
                    sent = true;
                    break;
                }
                Err(TrySendError::Full(_)) => continue,
                Err(TrySendError::Disconnected(_)) => {
                    return Err(TransportError::Unavailable(
                        "conductor transport thread stopped".to_string(),
                    ));
                }
            }
        }
        if !sent {
            return Err(TransportError::Overloaded);
        }
        match answer.recv_timeout(timeout + Duration::from_millis(20)) {
            Ok(result) => result,
            Err(RecvTimeoutError::Timeout) => {
                if started.load(Ordering::Acquire) {
                    Err(TransportError::Timeout)
                } else {
                    // The worker never began: the wait was in this router's
                    // mailbox, not on the backend.
                    Err(TransportError::Overloaded)
                }
            }
            Err(RecvTimeoutError::Disconnected) => Err(TransportError::Unavailable(
                "conductor transport thread stopped".to_string(),
            )),
        }
    }
}

impl Drop for HttpTransport {
    fn drop(&mut self) {
        // Closing every mailbox ends the worker loops; dropping each client on
        // its own thread is what keeps this safe inside an async runtime.
        self.jobs.take();
    }
}

impl Transport for HttpTransport {
    fn post(&self, path: &str, body: &[u8]) -> Result<Vec<u8>, TransportError> {
        self.post_within(path, body, Duration::from_secs(1))
    }

    fn get(&self, path: &str) -> Result<Vec<u8>, TransportError> {
        self.get_within(path, Duration::from_secs(1))
    }

    fn post_within(
        &self,
        path: &str,
        body: &[u8],
        timeout: Duration,
    ) -> Result<Vec<u8>, TransportError> {
        self.call(
            path,
            Method::Post(bytes::Bytes::copy_from_slice(body)),
            timeout,
        )
    }

    fn get_within(&self, path: &str, timeout: Duration) -> Result<Vec<u8>, TransportError> {
        self.call(path, Method::Get, timeout)
    }
}

fn serve(receiver: Receiver<Job>, base: String, connect: Duration) {
    let client = match reqwest::blocking::Client::builder()
        .connect_timeout(connect)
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
        if job.deadline <= Instant::now() {
            // The caller has already timed out; do not perform the request.
            let _ = job.reply.send(Err(TransportError::Overloaded));
            continue;
        }
        job.started.store(true, Ordering::Release);
        let remaining = job.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            // reqwest treats a zero timeout as "no timeout"; never hand it a
            // request the caller has already given up on.
            let _ = job.reply.send(Err(TransportError::Overloaded));
            continue;
        }
        let _ = job.reply.send(execute(&client, &base, &job, remaining));
    }
}

fn execute(
    client: &reqwest::blocking::Client,
    base: &str,
    job: &Job,
    timeout: Duration,
) -> Result<Vec<u8>, TransportError> {
    if timeout.is_zero() {
        return Err(TransportError::Overloaded);
    }
    let url = format!("{base}{}", job.path);
    let request = match &job.method {
        Method::Get => client.get(&url),
        Method::Post(body) => client
            .post(&url)
            .header(reqwest::header::CONTENT_TYPE, "application/msgpack")
            .header(reqwest::header::ACCEPT, "application/msgpack")
            .body(body.clone()),
    };
    let response = request.timeout(timeout).send().map_err(|error| {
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

    /// A retry walks every mailbox exactly once from the round-robin start;
    /// it must not revisit one queue while another free queue is skipped.
    #[test]
    fn mailbox_order_covers_every_queue_once() {
        for start in 0..4 {
            let order: Vec<usize> = mailbox_order(start, 4).collect();
            let mut sorted = order.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, vec![0, 1, 2, 3], "start {start}: {order:?}");
        }
    }

    /// A zero budget must never reach the network (a zero reqwest timeout
    /// means "no timeout"). The job is answered `Overloaded` without a request.
    #[test]
    fn a_zero_budget_is_overloaded_without_a_request() {
        let transport = HttpTransport::new("http://127.0.0.1:1", Duration::from_millis(100))
            .expect("transport");
        let result = transport.post_within("/query", b"", Duration::ZERO);
        assert!(
            matches!(result, Err(TransportError::Overloaded)),
            "{result:?}"
        );
    }

    /// A server that accepts the connection and never answers exercises the
    /// caller-side deadline: the call must return `Timeout` within the budget,
    /// not wait for the server.
    #[test]
    fn an_unanswered_request_times_out_within_the_budget() {
        use std::io::{Read, Write};

        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = std::thread::spawn(move || {
            // Answer one request per mailbox so every worker's blocking HTTP
            // client is built before the deadline starts.
            for _ in 0..WORKER_THREADS {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let mut request = [0u8; 1024];
                let _ = stream.read(&mut request);
                stream
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    .expect("warm response");
            }
            if let Ok((_stream, _)) = listener.accept() {
                // Hold the connection open without responding.
                std::thread::sleep(Duration::from_secs(3));
            }
        });
        let transport = HttpTransport::new(&format!("http://{addr}"), Duration::from_millis(100))
            .expect("transport");
        for _ in 0..WORKER_THREADS {
            transport
                .post_within("/warm", b"", Duration::from_secs(10))
                .expect("warm request");
        }
        let started = std::time::Instant::now();
        let result = transport.post_within("/query", b"", Duration::from_millis(30));
        assert!(matches!(result, Err(TransportError::Timeout)), "{result:?}");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "the call must be bounded by the configured budget"
        );
        drop(server);
    }
}
