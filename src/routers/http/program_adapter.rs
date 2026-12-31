//! HTTP and gRPC response adaptation for Program lifecycle and token observations.
//!
//! This module handles transport envelopes. Identity parsing and admission
//! decisions happen before dispatch.

use super::completion_output::is_failed_completion as is_error_frame;
use super::sse::{sse_lines, FrameScanner};
use crate::backend::EngineOutcomeObserver;
use crate::program_core::{ProgramDispatch, ProgramUsageObservation};
use crate::routers::program::ProgramScheduler;
use crate::token_estimator::{MomentumTokenEstimator, TokenEstimateCalibration};
use axum::{
    body::{Body, Bytes},
    response::Response,
};
use futures_util::Stream;
use parking_lot::Mutex;
use serde_json::Value;
use std::pin::Pin;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, OnceLock,
};
use std::task::{Context, Poll};
use std::time::Instant;

pub(super) const MAX_SSE_LINE_BYTES: usize = 1024 * 1024;

/// A scrape and its cached result belong to one registration, not the URL.
pub(super) fn guard_registered_samples(
    epoch: &mut crate::admission::BackendObservationEpoch,
    registry: &Arc<crate::core::WorkerRegistry>,
    role: crate::core::WorkerType,
) {
    epoch.guard_sources(|id| {
        let worker = registry.get_by_url(id)?;
        if worker.worker_type() != role {
            return None;
        }
        let owner = Arc::downgrade(&worker);
        let registry = registry.clone();
        Some(move || owner.upgrade().is_some_and(|w| registry.is_current(&w)))
    });
}

/// Terminal marker required to count an HTTP stream as successful.
#[derive(Clone, Copy)]
pub(super) enum StreamEnd {
    Eof,
    OpenAiDone,
    /// Anthropic streams end with a `message_stop` event, not `[DONE]`.
    AnthropicMessageStop,
}

impl StreamEnd {
    pub(super) fn for_http_route(route: &str) -> Self {
        match route {
            "/v1/chat/completions" | "/v1/completions" => Self::OpenAiDone,
            "/v1/messages" => Self::AnthropicMessageStop,
            _ => Self::Eof,
        }
    }
}

#[derive(Clone)]
pub(super) struct ProgramCompletion {
    inner: Arc<ProgramCompletionInner>,
}

struct ProgramCompletionInner {
    scheduler: Arc<ProgramScheduler>,
    dispatch: ProgramDispatch,
    usage: Mutex<ProgramUsageAccumulator>,
    first_stream_output_at: OnceLock<Instant>,
    token_estimator: Arc<MomentumTokenEstimator>,
    token_estimate_calibration: TokenEstimateCalibration,
    finished: AtomicBool,
    finished_success: AtomicBool,
    observer: Arc<EngineOutcomeObserver>,
    pd_ttl: Mutex<Option<std::time::Duration>>,
    replacement_dispatch: Mutex<Option<ProgramDispatch>>,
}

impl ProgramCompletion {
    pub(super) fn new(
        scheduler: Arc<ProgramScheduler>,
        dispatch: ProgramDispatch,
        token_estimator: Arc<MomentumTokenEstimator>,
        token_estimate_calibration: TokenEstimateCalibration,
    ) -> Self {
        Self {
            inner: Arc::new(ProgramCompletionInner {
                scheduler,
                dispatch,
                usage: Mutex::new(ProgramUsageAccumulator::default()),
                first_stream_output_at: OnceLock::new(),
                token_estimator,
                token_estimate_calibration,
                finished: AtomicBool::new(false),
                finished_success: AtomicBool::new(false),
                observer: Arc::new(EngineOutcomeObserver::default()),
                pd_ttl: Mutex::new(None),
                replacement_dispatch: Mutex::new(None),
            }),
        }
    }

    pub(super) fn dispatch(&self) -> &ProgramDispatch {
        &self.inner.dispatch
    }

    pub(super) fn observe_json(&self, body: &[u8]) {
        self.inner.usage.lock().observe_json(body);
    }

    pub(super) fn observe_sse_chunk(&self, chunk: &[u8]) {
        if !chunk.is_empty() {
            let _ = self.inner.first_stream_output_at.set(Instant::now());
        }
        self.inner.usage.lock().observe_sse_chunk(chunk);
    }

    pub(super) fn restart_pd_attempt(&self) -> Option<ProgramDispatch> {
        let mut replacement = self.inner.replacement_dispatch.lock();
        // All copies of a response own the same single pre-output retry.
        if replacement.is_some()
            || self.inner.finished.load(Ordering::Acquire)
            || self.inner.first_stream_output_at.get().is_some()
        {
            return None;
        }
        let next = self
            .inner
            .scheduler
            .restart_pd_attempt(&self.inner.dispatch)?;
        *replacement = Some(next.clone());
        Some(next)
    }

    pub(super) fn set_pd_ttl(&self, ttl: std::time::Duration) {
        *self.inner.pd_ttl.lock() = Some(ttl);
    }

    pub(super) fn finish(&self, success: bool) {
        self.inner.finish(success, StreamEnd::Eof);
    }

    pub(super) fn finish_http_stream(&self, transport_success: bool, stream_end: StreamEnd) {
        self.inner.finish(transport_success, stream_end);
    }

    /// Terminal Engine outcome channel for the gRPC producer.
    pub(super) fn engine_observer(&self) -> Arc<EngineOutcomeObserver> {
        self.inner.observer.clone()
    }

    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(super) fn finished_success(&self) -> bool {
        self.inner.finished_success.load(Ordering::Acquire)
    }
}

/// Settle gRPC streams at EOF or cancellation. The buffered gRPC adapter has
/// already recorded the Engine outcome when response headers arrive.
pub(super) fn settle_grpc_response(
    response: Response,
    is_stream: bool,
    completion: ProgramCompletion,
) -> Response {
    if !response.status().is_success() {
        completion.finish(false);
        return response;
    }
    if !is_stream {
        // The gRPC buffered adapter has already read the Engine response and
        // recorded its usage in the completion observer, so the attempt settles
        // at header time exactly as before. The body passes through untouched.
        completion.finish(true);
        return response;
    }
    // Streaming attempts settle on the stream's terminal state: forward every
    // chunk while observing SSE usage/error frames, and finish once at EOF (or
    // failure). The body is never buffered ahead of the client.
    let (parts, body) = response.into_parts();
    let stream = ProgramSettlementBody {
        inner: Box::pin(body.into_data_stream()),
        completion: Some(completion),
    };
    Response::from_parts(parts, Body::from_stream(stream))
}

/// Body adapter that settles a Program attempt when the stream terminates.
struct ProgramSettlementBody {
    inner: Pin<Box<dyn Stream<Item = Result<Bytes, axum::Error>> + Send>>,
    completion: Option<ProgramCompletion>,
}

impl Stream for ProgramSettlementBody {
    type Item = Result<Bytes, axum::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.as_mut().get_mut();
        match this.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(chunk))) => {
                if let Some(completion) = &this.completion {
                    completion.observe_sse_chunk(&chunk);
                }
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(error))) => {
                if let Some(completion) = this.completion.take() {
                    completion.finish(false);
                }
                Poll::Ready(Some(Err(error)))
            }
            Poll::Ready(None) => {
                if let Some(completion) = this.completion.take() {
                    completion.finish(true);
                }
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for ProgramSettlementBody {
    fn drop(&mut self) {
        // Client cancellation or an early stream closure still settles once.
        if let Some(completion) = self.completion.take() {
            completion.finish(false);
        }
    }
}

/// Request the final usage frame upstream, preserving original raw options
/// (including unknown fields and explicit nulls) when raw JSON is available.
pub(super) fn prepare_stream_usage_body<T: serde::Serialize>(
    raw_body: Option<&[u8]>,
    request: &T,
) -> Option<Value> {
    let mut value = raw_body
        .and_then(|body| serde_json::from_slice::<Value>(body).ok())
        .or_else(|| serde_json::to_value(request).ok())?;
    let object = value.as_object_mut()?;
    match object.get_mut("stream_options") {
        Some(Value::Object(options)) => {
            options.insert("include_usage".to_string(), Value::Bool(true));
            // Enabling usage must not add statistics to ordinary deltas when
            // the client disabled usage. Only the final usage-only frame can
            // be hidden without changing the client's content frames.
            if let Some(continuous) = options.get_mut("continuous_usage_stats") {
                *continuous = Value::Bool(false);
            }
        }
        _ => {
            object.insert(
                "stream_options".to_string(),
                serde_json::json!({"include_usage": true}),
            );
        }
    }
    Some(value)
}

const UTF8_BOM: &[u8] = b"\xef\xbb\xbf";

// Until the first field starts, the buffer holds only a possible BOM
// prefix. Consume it before scanning lines or charging the event limit.
fn take_initial_bom(buffer: &mut Vec<u8>, started: &mut bool, chunk: &mut &[u8]) -> bool {
    if *started {
        return false;
    }
    let remaining = &UTF8_BOM[buffer.len()..];
    if chunk.len() < remaining.len() && remaining.starts_with(chunk) {
        buffer.extend_from_slice(chunk);
        *chunk = &[];
        return false;
    }
    *started = true;
    let Some(tail) = chunk.strip_prefix(remaining) else {
        return false;
    };
    buffer.clear();
    *chunk = tail;
    true
}

/// Hide usage requested by the router. A single JSON payload can span
/// several data fields, so decide only at an event boundary or EOF.
#[derive(Default)]
pub(super) struct SseUsageStripper {
    scanner: FrameScanner,
    pending: Vec<u8>,
    error_event: bool,
    prefix_ends_cr: bool,
    started: bool,
}

fn data_field(line: &[u8]) -> Option<&[u8]> {
    // While buffering, the first field can still include its line ending.
    match line.strip_prefix(b"data")? {
        [] | [b'\r' | b'\n', ..] => Some(b""),
        value => value.strip_prefix(b":"),
    }
}

impl SseUsageStripper {
    pub(super) fn push(&mut self, mut chunk: &[u8]) -> Result<Option<Bytes>, &'static str> {
        let mut out = Vec::new();
        if take_initial_bom(&mut self.pending, &mut self.started, &mut chunk) {
            out.extend_from_slice(UTF8_BOM);
        }
        for part in chunk.split_inclusive(|byte| matches!(byte, b'\r' | b'\n')) {
            let end = self.scanner.frame_end(part).is_some();
            if part.len() > MAX_SSE_LINE_BYTES.saturating_sub(self.pending.len()) {
                self.pending.clear();
                return Err("upstream SSE event exceeds the 1 MiB usage-filter limit");
            }
            self.pending.extend_from_slice(part);
            if end {
                self.emit(&mut out);
            } else if matches!(part.last(), Some(b'\r' | b'\n'))
                && data_field(&self.pending).is_none()
            {
                // Forward comments and metadata before the first data field
                // immediately. Retain their event type for error handling.
                self.prefix_ends_cr = self.pending.ends_with(b"\r");
                if let Some(name) = sse_event_name(&self.pending[..self.pending.len() - 1]) {
                    self.error_event = matches!(name, b"error" | b"abort");
                }
                out.append(&mut self.pending);
            }
        }
        Ok((!out.is_empty()).then(|| Bytes::from(out)))
    }

    fn emit(&mut self, out: &mut Vec<u8>) {
        let mut data = Vec::new();
        for (line, _) in sse_lines(&self.pending) {
            if let Some(name) = sse_event_name(line) {
                self.error_event = matches!(name, b"error" | b"abort");
            }
            if let Some(value) = data_field(line) {
                data.extend_from_slice(value);
                data.push(b'\n');
            }
        }
        if !self.error_event && is_usage_payload(&data) {
            // Keep id, retry, comments and the original event delimiter.
            for (line, ending) in sse_lines(&self.pending) {
                if data_field(line).is_none() {
                    // Removing a data line must not join a preceding CR and
                    // the blank LF into one line ending.
                    if self.prefix_ends_cr && line.is_empty() && ending == b"\n" {
                        out.push(b'\n');
                    }
                    self.prefix_ends_cr = ending == b"\r";
                    out.extend_from_slice(line);
                    out.extend_from_slice(ending);
                }
            }
            self.pending.clear();
        } else {
            out.append(&mut self.pending);
        }
        self.error_event = false;
        self.prefix_ends_cr = false;
    }

    pub(super) fn finish(&mut self) -> Option<Bytes> {
        let mut out = Vec::new();
        self.emit(&mut out);
        self.scanner = FrameScanner::default();
        (!out.is_empty()).then(|| Bytes::from(out))
    }
}

/// The joined `data:` payload of one SSE event is an Anthropic `message_stop`.
/// The caller also requires the event to be named `message_stop`.
fn is_message_stop(data: &[u8]) -> bool {
    serde_json::from_slice::<Value>(data.trim_ascii())
        .is_ok_and(|value| value.get("type").and_then(Value::as_str) == Some("message_stop"))
}

fn sse_data(line: &[u8]) -> Option<&[u8]> {
    Some(line.strip_prefix(b"data:")?.trim_ascii())
}

/// The value of an `event:` field line, read as an SSE client does: a lone
/// `event` is an empty name, and one space after the colon is dropped.
fn sse_event_name(line: &[u8]) -> Option<&[u8]> {
    if line == b"event" {
        return Some(b"");
    }
    let value = line.strip_prefix(b"event:")?;
    Some(value.strip_prefix(b" ").unwrap_or(value))
}

fn top_level_usage(value: &Value) -> Option<&Value> {
    value.get("usage").filter(|usage| !usage.is_null())
}

/// Whether the joined SSE data is a usage-only payload.
///
/// Only the trailing frame emitted for `stream_options.include_usage` may be
/// removed. A backend that also attaches `usage` (possibly `null`) to ordinary
/// deltas, or emits usage alongside non-empty `choices`, must keep those
/// frames: dropping them would lose content, tool calls and finish reasons.
/// Error frames must also survive, even when they include usage.
fn is_usage_payload(data: &[u8]) -> bool {
    let Ok(value) = serde_json::from_slice::<Value>(data) else {
        return false;
    };
    !is_error_frame(&value)
        && top_level_usage(&value).is_some()
        && value
            .get("choices")
            .and_then(Value::as_array)
            .is_none_or(Vec::is_empty)
}

impl ProgramCompletionInner {
    fn finish(&self, mut success: bool, stream_end: StreamEnd) {
        if self.finished.swap(true, Ordering::AcqRel) {
            return;
        }
        let (mut usage, wire_error, saw_done, saw_message_stop) = {
            let mut accumulator = self.usage.lock();
            accumulator.finish_sse();
            (
                accumulator.observation,
                accumulator.wire_error,
                accumulator.saw_done,
                accumulator.saw_message_stop,
            )
        };
        // The gRPC producer knows the Engine's final counts even when the client
        // did not ask for a wire `usage` chunk; prefer them over missing SSE.
        if let Some(engine_usage) = self.observer.usage() {
            // gRPC wire usage falls back to the Router's prepared count when
            // Engine prompt_info is absent. The producer's observation is
            // authoritative, including None: never verify a prepared count
            // against its own synthetic wire copy. HTTP has no producer usage
            // observation, so its independently reported wire count is kept.
            usage.prompt_tokens = engine_usage.prompt_tokens;
            usage.completion_tokens = usage
                .completion_tokens
                .max(Some(engine_usage.completion_tokens));
        }
        if self.observer.failed() {
            // A producer error frame (timeout, tonic error, premature EOF) is
            // not a successful completion even though the SSE body ended.
            success = false;
        }
        let saw_end = match stream_end {
            StreamEnd::Eof => true,
            StreamEnd::OpenAiDone => saw_done,
            StreamEnd::AnthropicMessageStop => saw_message_stop,
        };
        if wire_error || !saw_end {
            success = false;
        }
        let decode_seconds = self.first_stream_output_at.get().map(|first_output| {
            Instant::now()
                .saturating_duration_since(*first_output)
                .as_secs_f64()
        });
        let replacement = self.replacement_dispatch.lock();
        let dispatch = replacement.as_ref().unwrap_or(&self.dispatch);
        // V0 no-return labeling depends on upstream honoring the existing contract:
        // `expected_resume=false` means no later model request is expected after this round.
        let terminate = !dispatch.expected_resume();
        let pd_ttl = *self.pd_ttl.lock();
        let accepted = self.scheduler.settle_attempt(
            dispatch,
            success,
            terminate,
            usage,
            decode_seconds,
            pd_ttl,
        );
        drop(replacement);
        if !accepted {
            return;
        }
        self.finished_success.store(success, Ordering::Release);
        if success {
            self.token_estimator
                .observe_feedback(&self.token_estimate_calibration, usage.prompt_tokens);
        }
    }
}

impl Drop for ProgramCompletionInner {
    fn drop(&mut self) {
        self.finish(false, StreamEnd::Eof);
    }
}

#[derive(Debug, Default)]
struct ProgramUsageAccumulator {
    observation: ProgramUsageObservation,
    sse_buffer: Vec<u8>,
    sse_started: bool,
    /// A wire-level error payload ended the stream; the body-level EOF must not
    /// be treated as success.
    wire_error: bool,
    saw_done: bool,
    /// Set only when a `message_stop` event is terminated by its blank line;
    /// an SSE client discards an unterminated event at EOF, so it must not
    /// settle an Anthropic round as successful.
    saw_message_stop: bool,
    /// `data:` field values of the current SSE event, joined with `\n` as an
    /// SSE client does. Each `data:` line is still read on its own as it
    /// arrives; an event with several `data:` lines is read again, joined, at
    /// its blank line, so JSON split across fields is not lost.
    event_data: Vec<u8>,
    event_data_lines: usize,
    /// The current SSE event is named `message_stop` (the last `event:` field
    /// wins, as in a client). Reset at every blank line, so an unnamed event
    /// never inherits the name of the one before it.
    event_is_message_stop: bool,
    /// The last chunk ended in CR; an LF opening the next one is its CRLF.
    after_cr: bool,
    /// The current event outgrew `MAX_SSE_LINE_BYTES`; skip it up to its blank line.
    event_overflow: bool,
}

impl ProgramUsageAccumulator {
    fn observe_json(&mut self, body: &[u8]) {
        if let Ok(value) = serde_json::from_slice::<Value>(body) {
            self.wire_error |= is_error_frame(&value);
            self.observe_value(&value);
        }
    }

    /// Splits lines the way an SSE client does: CRLF, LF or a bare CR ends a
    /// line, including a CRLF split across chunks.
    fn observe_sse_chunk(&mut self, mut chunk: &[u8]) {
        if std::mem::take(&mut self.after_cr) {
            chunk = chunk.strip_prefix(b"\n").unwrap_or(chunk);
        }
        take_initial_bom(&mut self.sse_buffer, &mut self.sse_started, &mut chunk);
        self.sse_buffer.extend_from_slice(chunk);
        while let Some(end) = self
            .sse_buffer
            .iter()
            .position(|byte| matches!(byte, b'\n' | b'\r'))
        {
            let mut consumed = end + 1;
            if self.sse_buffer[end] == b'\r' {
                match self.sse_buffer.get(end + 1) {
                    Some(b'\n') => consumed += 1,
                    Some(_) => {}
                    // The LF of a CRLF may open the next chunk.
                    None => self.after_cr = true,
                }
            }
            let mut line = self.sse_buffer.drain(..consumed).collect::<Vec<_>>();
            line.truncate(end);
            self.observe_sse_line(&line);
        }
        if self.sse_buffer.len() > MAX_SSE_LINE_BYTES {
            self.sse_buffer.clear();
        }
    }

    fn finish_sse(&mut self) {
        self.after_cr = false;
        if !self.sse_buffer.is_empty() {
            let line = std::mem::take(&mut self.sse_buffer);
            self.observe_sse_line(&line);
        }
        // A body that ends without the final blank line: its usage is still
        // read, but the client discards the event, so a terminal marker in it
        // does not count.
        self.dispatch_sse_event(false);
    }

    /// `line` comes without its terminator. Only an empty line ends an event,
    /// and only a line that starts with `data:` is a data field: a client does
    /// not trim either, so neither does this.
    fn observe_sse_line(&mut self, line: &[u8]) {
        if line.is_empty() {
            self.dispatch_sse_event(true);
            return;
        }
        if std::str::from_utf8(line).is_err() {
            return;
        }
        if let Some(name) = sse_event_name(line) {
            self.event_is_message_stop = name == b"message_stop";
            return;
        }
        // Comments and other fields (`id:`, `retry:`) carry no data.
        let Some(data) = sse_data(line) else {
            return;
        };
        // Observations are idempotent (flags and max-merged usage), so reading
        // a single-line event here and never again keeps the old behavior for
        // streams that omit the blank line between events.
        self.observe_sse_data(data);
        if self.event_overflow {
            return;
        }
        let separator = usize::from(self.event_data_lines > 0);
        if self.event_data.len() + separator + data.len() > MAX_SSE_LINE_BYTES {
            self.event_data.clear();
            self.event_data_lines = 0;
            self.event_overflow = true;
            return;
        }
        if self.event_data_lines > 0 {
            self.event_data.push(b'\n');
        }
        self.event_data.extend_from_slice(data);
        self.event_data_lines += 1;
    }

    /// Ends the current event; `terminated` is false only for the EOF flush.
    fn dispatch_sse_event(&mut self, terminated: bool) {
        self.event_overflow = false;
        let lines = std::mem::take(&mut self.event_data_lines);
        let data = std::mem::take(&mut self.event_data);
        let named_message_stop = std::mem::take(&mut self.event_is_message_stop);
        if lines > 1 {
            self.observe_sse_data(&data);
        }
        // `message_stop` is read only from the complete, joined payload of an
        // event named `message_stop`: a client decodes the event as a whole and
        // dispatches on its name, so one `data:` field that parses on its own,
        // or a matching payload in an unnamed or `ping` event, does not make
        // the event terminal.
        self.saw_message_stop |=
            terminated && lines > 0 && named_message_stop && is_message_stop(&data);
    }

    fn observe_sse_data(&mut self, data: &[u8]) {
        let data = data.trim_ascii();
        if data == b"[DONE]" {
            self.saw_done = true;
            return;
        }
        // Ordinary deltas without usage or error metadata need no JSON decode.
        if data
            .windows(7)
            .any(|window| matches!(window, b"\"error\"" | b"\"usage\""))
        {
            self.observe_json(data);
        }
    }

    fn observe_value(&mut self, value: &Value) {
        for usage in [
            top_level_usage(value),
            value.pointer("/message/usage"),
            value.pointer("/response/usage"),
        ]
        .into_iter()
        .flatten()
        {
            let cache_read = first_u64(
                usage,
                &[
                    "cache_read_input_tokens",
                    "cached_input_tokens",
                    "cached_tokens",
                ],
            );
            let cache_creation = first_u64(usage, &["cache_creation_input_tokens"]);
            let prompt_tokens = usage
                .get("prompt_tokens")
                .and_then(serde_json::Value::as_u64)
                .or_else(|| {
                    usage
                        .get("input_tokens")
                        .and_then(serde_json::Value::as_u64)
                        .map(|tokens| {
                            tokens
                                .saturating_add(cache_read.unwrap_or(0))
                                .saturating_add(cache_creation.unwrap_or(0))
                        })
                })
                .and_then(|tokens| usize::try_from(tokens).ok());
            let completion_tokens = first_usize(usage, &["completion_tokens", "output_tokens"]);
            let cached_prompt_tokens = usage
                .pointer("/prompt_tokens_details/cached_tokens")
                .and_then(serde_json::Value::as_u64)
                .or_else(|| {
                    usage
                        .pointer("/input_tokens_details/cached_tokens")
                        .and_then(serde_json::Value::as_u64)
                })
                .or(cache_read)
                .and_then(|tokens| usize::try_from(tokens).ok());
            self.observation.merge(ProgramUsageObservation {
                prompt_tokens,
                completion_tokens,
                cached_prompt_tokens,
            });
        }
    }
}

fn first_usize(value: &serde_json::Value, fields: &[&str]) -> Option<usize> {
    first_u64(value, fields).and_then(|tokens| usize::try_from(tokens).ok())
}

fn first_u64(value: &serde_json::Value, fields: &[&str]) -> Option<u64> {
    fields
        .iter()
        .find_map(|field| value.get(*field).and_then(serde_json::Value::as_u64))
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::backend::outcome::EngineUsage;

    #[test]
    fn regular_samples_follow_the_registration_even_when_the_url_is_reused() {
        use crate::core::{BasicWorker, WorkerRegistry, WorkerType};
        use crate::program_scheduling::BackendObservation;
        let registry = Arc::new(WorkerRegistry::new());
        let scheduler = ProgramScheduler::new(ProgramSchedulerConfig::default());
        let url = "http://a";
        let replace =
            || registry.register(Arc::new(BasicWorker::new(url.into(), WorkerType::Regular)));
        replace();
        let ranks = [ProgramTarget {
            id: url.into(),
            base_url: url.into(),
            dp_rank: None,
        }];
        scheduler.sync_targets("m", &ranks);
        let begin = || {
            let mut epoch = scheduler.begin_observation(&ranks);
            guard_registered_samples(&mut epoch, &registry, WorkerType::Regular);
            epoch
        };
        let apply = |epoch| {
            scheduler.apply_observations(
                epoch,
                [BackendObservation {
                    target_id: url.into(),
                    base_url: url.into(),
                    dp_rank: None,
                    kv_cache_usage: Some(0.9),
                    running_requests: Some(1),
                    waiting_requests: Some(4),
                    observed_at: Instant::now(),
                }],
            )
        };
        let fresh = || scheduler.diagnostics().ranks[0].observation_fresh;
        apply(begin());
        assert!(fresh());
        let pending = begin();
        replace();
        assert!(!fresh());
        apply(pending);
        assert!(!fresh());
        apply(begin());
        assert!(fresh());
    }

    #[test]
    fn sse_usage_stripper_only_drops_the_final_usage_only_frame() {
        let mut stripper = SseUsageStripper::default();
        let first = b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n";
        assert_eq!(stripper.push(first).unwrap().as_deref(), Some(&first[..]));
        // Ordinary deltas may carry a null `usage`, or even a usage object,
        // next to non-empty choices; both must be preserved.
        let null_usage =
            b"data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}],\"usage\":null}\n\n";
        assert_eq!(
            stripper.push(null_usage).unwrap().as_deref(),
            Some(&null_usage[..])
        );
        let usage_with_choices =
            b"data: {\"choices\":[{\"delta\":{\"content\":\"!\"}}],\"usage\":{\"prompt_tokens\":3}}\n\n";
        assert_eq!(
            stripper.push(usage_with_choices).unwrap().as_deref(),
            Some(&usage_with_choices[..])
        );
        // Failure information is never a usage-only event. Cover both error
        // envelopes, including a final line without a newline.
        for error in [
            &b"data: {\"error\":{\"message\":\"failed\"},\"usage\":{\"prompt_tokens\":3}}\n\n"[..],
            &b"data: {\"object\":\"error\",\"message\":\"failed\",\"choices\":[],\"usage\":{\"prompt_tokens\":3}}\r\n\r\n"[..],
        ] {
            assert_eq!(stripper.push(error).unwrap().as_deref(), Some(error));
            let unterminated = error.trim_ascii_end();
            assert!(stripper.push(unterminated).unwrap().is_none());
            assert_eq!(stripper.finish().as_deref(), Some(unterminated));
        }
        // The final usage-only frame is dropped even when split across chunks.
        let part_a = b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3";
        let part_b = b"}}\n\n";
        assert!(stripper.push(part_a).unwrap().is_none());
        assert_eq!(stripper.push(part_b).unwrap().as_deref(), Some(&b"\n"[..]));
        assert!(stripper.finish().is_none());
    }

    #[test]
    fn usage_filter_joins_data_fields_and_preserves_other_events() {
        for eol in ["\n", "\r\n", "\r"] {
            let text = "data\ndata: {\"choices\":[{\"text\":\"hi\"}],\ndata: \"usage\":null}\n\n";
            let error = concat!(
                "event: error\ndata: {\"usage\":{\"prompt_tokens\":3}}\n\n",
                "event: abort\ndata: {\"choices\":[],\"usage\":{}}\n\n",
                "data: {\"type\":\"error\",\ndata: \"usage\":{}}\n\n",
                "data: {\"usage\":{}}\nevent: abort\n\n",
            );
            let usage = "id: 3\ndata\ndata: {\"choices\":[],\ndata\ndata: \"usage\":{\"prompt_tokens\":3}}\n\n";
            let done = "data: [DONE]\n\n";
            let wire = format!("{text}{error}{usage}{done}").replace('\n', eol);
            let expected = format!("{text}{error}id: 3\n\n{done}").replace('\n', eol);
            for width in [1, 7, wire.len()] {
                let mut stripper = SseUsageStripper::default();
                let mut out = Vec::new();
                for chunk in wire.as_bytes().chunks(width) {
                    if let Some(bytes) = stripper.push(chunk).unwrap() {
                        out.extend_from_slice(&bytes);
                    }
                }
                if let Some(tail) = stripper.finish() {
                    out.extend_from_slice(&tail);
                }
                assert_eq!(out, expected.as_bytes(), "eol={eol:?}, width={width}");
            }
        }
    }

    #[test]
    fn usage_filter_preserves_event_names_and_mixed_line_boundaries() {
        let data = "data: {\"choices\":[],\"usage\":{}}\n\n";
        for (prefix, expected) in [
            ("\u{feff}", "\u{feff}\n".to_owned()),
            (
                "\u{feff}event: error\n",
                format!("\u{feff}event: error\n{data}"),
            ),
            (": ping\n\n\u{feff}", format!(": ping\n\n\u{feff}{data}")),
            ("event: usage\r", "event: usage\r\n\n".to_owned()),
            ("event: error \n", "event: error \n\n".to_owned()),
            (
                "event: error\nevent \n",
                format!("event: error\nevent \n{data}"),
            ),
        ] {
            let wire = format!("{prefix}{data}data: [DONE]\n\n");
            for width in [1, wire.len()] {
                let mut filter = SseUsageStripper::default();
                let mut out = Vec::new();
                for part in wire.as_bytes().chunks(width) {
                    if let Some(bytes) = filter.push(part).unwrap() {
                        out.extend_from_slice(&bytes);
                    }
                }
                assert!(filter.finish().is_none());
                assert_eq!(out, format!("{expected}data: [DONE]\n\n").as_bytes());
            }
        }
    }

    #[test]
    fn usage_filter_bounds_a_split_event_and_filters_a_tail_at_eof() {
        let mut stripper = SseUsageStripper::default();
        assert!(stripper
            .push(b"data: {\"choices\":[],\ndata: \"usage\":{}}")
            .unwrap()
            .is_none());
        assert!(stripper.finish().is_none());
        let line = format!("data: {}\n", "x".repeat(MAX_SSE_LINE_BYTES / 2));
        assert!(stripper.push(line.as_bytes()).unwrap().is_none());
        assert!(stripper.push(line.as_bytes()).is_err());
    }

    #[test]
    fn usage_filter_excludes_the_initial_bom_from_the_event_limit() {
        let mut wire = b"\xef\xbb\xbfdata: ".to_vec();
        wire.resize(3 + MAX_SSE_LINE_BYTES - 2, b'x');
        wire.extend_from_slice(b"\n\n");
        for split in 0..=3 {
            let mut filter = SseUsageStripper::default();
            let mut out = Vec::new();
            for chunk in [&wire[..split], &wire[split..]] {
                if let Some(bytes) = filter.push(chunk).unwrap() {
                    out.extend_from_slice(&bytes);
                }
            }
            assert_eq!(out, wire);
        }
    }

    #[test]
    fn sse_usage_stripper_bounds_partial_lines_without_limiting_complete_chunks() {
        let limit = MAX_SSE_LINE_BYTES;
        let mut stripper = SseUsageStripper::default();
        assert!(stripper.push(&vec![b'x'; limit]).unwrap().is_none());
        assert_eq!(stripper.pending.len(), limit);
        assert!(stripper.push(b"x").is_err());
        assert!(stripper.pending.is_empty());
        assert!(stripper.push(&vec![b'x'; limit + 1]).is_err());
        assert!(stripper.pending.is_empty());
        let mut line = vec![b'x'; limit - 1];
        line.push(b'\n');
        // Non-data lines need no event buffering, even in a chunk over 1 MiB.
        let chunk = line.repeat(2);
        assert_eq!(stripper.push(&chunk).unwrap().unwrap().as_ref(), chunk);
        assert!(stripper.pending.is_empty());
    }

    #[test]
    fn inject_stream_usage_keeps_other_options() {
        let request = serde_json::json!({
            "model": "m",
            "stream": true,
            "stream_options": {"include_usage": false, "continuous_usage_stats": true, "other_option": 7}
        });
        let body = prepare_stream_usage_body(None, &request).unwrap();
        assert_eq!(
            body["stream_options"]["include_usage"],
            serde_json::Value::Bool(true)
        );
        assert_eq!(body["stream_options"]["continuous_usage_stats"], false);
        assert_eq!(body["stream_options"]["other_option"], 7);
        let request = serde_json::json!({"model": "m", "stream": true});
        let without = prepare_stream_usage_body(None, &request).unwrap();
        assert_eq!(
            without["stream_options"]["include_usage"],
            serde_json::Value::Bool(true)
        );
    }
    use crate::program_core::{ProgramIdentity, ProgramSchedulerConfig, ProgramTarget};
    use crate::token_estimator::TokenEstimateScope;

    #[test]
    fn parses_openai_and_anthropic_usage_without_double_counting() {
        let mut accumulator = ProgramUsageAccumulator::default();
        accumulator.observe_json(
            br#"{"usage":{"input_tokens":10,"cache_read_input_tokens":30,"cache_creation_input_tokens":20,"output_tokens":5}}"#,
        );
        assert_eq!(accumulator.observation.prompt_tokens, Some(60));
        assert_eq!(accumulator.observation.cached_prompt_tokens, Some(30));
        assert_eq!(accumulator.observation.completion_tokens, Some(5));
    }

    #[test]
    fn sse_prefilter_reads_usage_after_a_split_bom() {
        let mut accumulator = ProgramUsageAccumulator::default();
        for byte in b"\xef\xbb\xbfdata: {\"usage\":{\"prompt_tokens\":3}}\n\ndata: [DONE]\n\n" {
            accumulator.observe_sse_chunk(std::slice::from_ref(byte));
        }
        assert_eq!(accumulator.observation.prompt_tokens, Some(3));
        assert!(accumulator.saw_done);
    }

    #[test]
    fn sse_prefilter_preserves_usage_across_chunk_boundaries() {
        let mut accumulator = ProgramUsageAccumulator::default();
        accumulator
            .observe_sse_chunk(b"data: {\"choices\":[{\"delta\":{\"content\":\"usage-free\"}}]}\n");
        assert_eq!(accumulator.observation, ProgramUsageObservation::default());

        accumulator.observe_sse_chunk(b"data: {\"usage\":{\"prompt_tokens\":12,");
        accumulator.observe_sse_chunk(b"\"completion_tokens\":3}}\n\ndata: [DONE]\n");
        assert_eq!(accumulator.observation.prompt_tokens, Some(12));
        assert_eq!(accumulator.observation.completion_tokens, Some(3));
    }

    #[test]
    fn sse_done_is_a_data_marker_and_can_cross_chunk_boundaries() {
        let mut accumulator = ProgramUsageAccumulator::default();
        accumulator.observe_sse_chunk(b": comment containing data: [DONE]\r\n\r\n");
        assert!(!accumulator.saw_done);
        accumulator.observe_sse_chunk(b"data: [DO");
        assert!(!accumulator.saw_done);
        accumulator.observe_sse_chunk(b"NE]\r\n\r\n");
        assert!(accumulator.saw_done);
    }

    #[test]
    fn sse_terminal_markers_are_read_per_event_not_per_data_line() {
        // A compliant upstream may split one event's JSON across several `data:`
        // fields; a client joins them at the blank line.
        let mut accumulator = ProgramUsageAccumulator::default();
        accumulator.observe_sse_chunk(b"event: message_stop\ndata: {\"type\":\r\n");
        assert!(!accumulator.saw_message_stop);
        accumulator.observe_sse_chunk(b"data: \"message_stop\"}\r\n");
        assert!(!accumulator.saw_message_stop);
        accumulator.observe_sse_chunk(b"\r\n");
        assert!(accumulator.saw_message_stop);

        let mut accumulator = ProgramUsageAccumulator::default();
        accumulator.observe_sse_chunk(b"data: {\"usage\":{\"prompt_tokens\":12,\n");
        accumulator.observe_sse_chunk(b": keepalive\ndata: \"completion_tokens\":3}}\n\n");
        assert_eq!(accumulator.observation.prompt_tokens, Some(12));
        assert_eq!(accumulator.observation.completion_tokens, Some(3));

        // One field parses as `message_stop` on its own, but the joined
        // payload is not JSON, so the client cannot decode a terminal event.
        for body in [
            &b"event: message_stop\ndata: {\"type\":\"message_stop\"}\ndata: }\n\n"[..],
            &b"data: {\"type\":\"message_stop\"}\r\ndata: {\"type\":\"message_stop\"}\r\n\r\n"[..],
        ] {
            let mut accumulator = ProgramUsageAccumulator::default();
            accumulator.observe_sse_chunk(body);
            accumulator.finish_sse();
            assert!(!accumulator.saw_message_stop);
        }
        // A single-field `message_stop` still settles once terminated.
        let mut accumulator = ProgramUsageAccumulator::default();
        accumulator.observe_sse_chunk(b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n");
        assert!(!accumulator.saw_message_stop);
        accumulator.observe_sse_chunk(b"\n");
        assert!(accumulator.saw_message_stop);

        // The event must be named `message_stop`: an unnamed event, a `ping`,
        // or a payload whose event was renamed by a later `event:` field is
        // ignored by an Anthropic client.
        for body in [
            &b"data: {\"type\":\"message_stop\"}\n\n"[..],
            &b"event: ping\ndata: {\"type\":\"message_stop\"}\n\n"[..],
            &b"event\ndata: {\"type\":\"message_stop\"}\n\n"[..],
            &b"event: message_stop\nevent: ping\ndata: {\"type\":\"message_stop\"}\n\n"[..],
            &b"event:  message_stop\ndata: {\"type\":\"message_stop\"}\n\n"[..],
        ] {
            let mut accumulator = ProgramUsageAccumulator::default();
            accumulator.observe_sse_chunk(body);
            accumulator.finish_sse();
            assert!(!accumulator.saw_message_stop);
        }
        // The name is reset at each blank line: a named event with another
        // payload does not lend its name to the unnamed event after it.
        let mut accumulator = ProgramUsageAccumulator::default();
        accumulator.observe_sse_chunk(
            b"event: message_stop\ndata: {\"type\":\"ping\"}\n\ndata: {\"type\":\"message_stop\"}\n\n",
        );
        assert!(!accumulator.saw_message_stop);
        // One space after the colon is optional, and the last name wins.
        for body in [
            &b"event:message_stop\ndata: {\"type\":\"message_stop\"}\n\n"[..],
            &b"event: ping\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"[..],
        ] {
            let mut accumulator = ProgramUsageAccumulator::default();
            accumulator.observe_sse_chunk(body);
            assert!(accumulator.saw_message_stop);
        }

        // Fragments of two different events are not joined into a marker.
        let mut accumulator = ProgramUsageAccumulator::default();
        accumulator.observe_sse_chunk(b"data: {\"type\":\n\ndata: \"message_stop\"}\n\n");
        assert!(!accumulator.saw_message_stop);

        // A body that ends without the blank line never delivers its last
        // event to the client, so a truncated `message_stop` does not count,
        // whether its data line was complete or not.
        for body in [
            &b"data: {\"type\":\ndata: \"message_stop\"}"[..],
            &b"data: {\"type\":\"message_stop\"}\n"[..],
            &b"data: {\"type\":\"message_stop\"}"[..],
        ] {
            let mut accumulator = ProgramUsageAccumulator::default();
            accumulator.observe_sse_chunk(body);
            accumulator.finish_sse();
            assert!(!accumulator.saw_message_stop);
        }

        // Usage in that unterminated last event is still read.
        let mut accumulator = ProgramUsageAccumulator::default();
        accumulator.observe_sse_chunk(b"data: {\"usage\":{\"prompt_tokens\":12}}");
        accumulator.finish_sse();
        assert_eq!(accumulator.observation.prompt_tokens, Some(12));
    }

    #[tokio::test]
    async fn anthropic_multiline_message_stop_completes_the_round() {
        let (_, completion) = settlement_fixture("multiline anthropic").await;
        completion.observe_sse_chunk(
            b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5}}}\n\n",
        );
        completion.observe_sse_chunk(
            b"event: message_stop\ndata: {\ndata: \"type\": \"message_stop\"\ndata: }\n\n",
        );
        completion.finish_http_stream(true, StreamEnd::AnthropicMessageStop);
        assert!(completion.finished_success());
    }

    #[tokio::test]
    async fn anthropic_escaped_message_stop_type_completes_the_round() {
        let (_, completion) = settlement_fixture("escaped anthropic stop").await;
        completion.observe_sse_chunk(
            b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5}}}\n\n",
        );
        completion
            .observe_sse_chunk(b"event: message_stop\ndata: {\"type\":\"\\u006dessage_stop\"}\n\n");
        completion.finish_http_stream(true, StreamEnd::AnthropicMessageStop);
        assert!(completion.finished_success());
    }

    #[tokio::test]
    async fn retry_attempts_complete_exactly_once_without_occupancy_leak() {
        let scheduler = Arc::new(ProgramScheduler::new(ProgramSchedulerConfig::default()));
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://worker".into(),
            dp_rank: None,
        };
        let identity = ProgramIdentity::from_request(
            None,
            Some(&serde_json::json!({"vllm_xargs":{"agentic_context":{
                "program_id":"program","task_id":null,"expected_resume":true
            }}})),
            Some("model"),
        )
        .unwrap()
        .unwrap();
        let estimator = Arc::new(MomentumTokenEstimator::default());

        let first_dispatch = scheduler
            .acquire(identity.clone(), 100, std::slice::from_ref(&target), None)
            .await
            .unwrap();
        let (_, first_calibration) = estimator.estimate(
            TokenEstimateScope::new("model", "/v1/chat/completions"),
            "first attempt",
        );
        let first = ProgramCompletion::new(
            scheduler.clone(),
            first_dispatch,
            estimator.clone(),
            first_calibration,
        );
        first.finish(false);
        first.finish(false);
        drop(first);

        let second_dispatch = scheduler
            .acquire(identity, 100, std::slice::from_ref(&target), None)
            .await
            .unwrap();
        let (_, second_calibration) = estimator.estimate(
            TokenEstimateScope::new("model", "/v1/chat/completions"),
            "second attempt",
        );
        let second = ProgramCompletion::new(
            scheduler.clone(),
            second_dispatch,
            estimator,
            second_calibration,
        );
        second.finish(true);
        second.finish(true);
        drop(second);

        let snapshot = scheduler.diagnostics();
        assert_eq!(snapshot.ranks.len(), 1);
        assert_eq!(snapshot.ranks[0].programs.len(), 1);
        assert_eq!(snapshot.ranks[0].programs[0].in_flight_requests, 0);
        assert_eq!(snapshot.ranks[0].programs[0].waiting_requests, 0);
        assert_eq!(snapshot.ranks[0].router_in_flight_requests, 0);
    }

    #[tokio::test]
    async fn expected_resume_false_marks_http_completion_terminal() {
        let scheduler = Arc::new(ProgramScheduler::new(ProgramSchedulerConfig::default()));
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://worker".into(),
            dp_rank: None,
        };
        let identity = ProgramIdentity::from_request(
            None,
            Some(&serde_json::json!({"vllm_xargs":{"agentic_context":{
                "program_id":"terminal","task_id":null,"expected_resume":false
            }}})),
            Some("model"),
        )
        .unwrap()
        .unwrap();
        let dispatch = scheduler
            .acquire(identity, 100, &[target], None)
            .await
            .unwrap();
        assert!(!dispatch.expected_resume());

        let estimator = Arc::new(MomentumTokenEstimator::default());
        let (_, calibration) = estimator.estimate(
            TokenEstimateScope::new("model", "/v1/chat/completions"),
            "terminal",
        );
        let completion =
            ProgramCompletion::new(scheduler.clone(), dispatch, estimator, calibration);
        completion.finish(true);

        let snapshot = scheduler.prediction_snapshot().unwrap();
        assert!(snapshot
            .return_time_profiles
            .iter()
            .any(|entry| entry.no_return_count >= 1.0));
    }

    #[tokio::test]
    async fn engine_usage_from_the_producer_is_used_without_wire_usage() {
        let (scheduler, completion) = settlement_fixture("observer usage").await;
        // The client did not ask for a wire usage chunk; the producer still
        // knows the Engine's counts.
        completion.engine_observer().record_usage(EngineUsage {
            prompt_tokens: Some(123),
            completion_tokens: 7,
        });
        completion.observe_sse_chunk(b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n");
        completion.finish(true);
        assert!(completion.finished_success());
        let snapshot = scheduler.diagnostics();
        assert_eq!(snapshot.ranks[0].programs[0].context_tokens, 123);
    }

    #[tokio::test]
    async fn http_wire_usage_remains_authoritative_without_a_producer_observation() {
        let (scheduler, completion) = settlement_fixture("HTTP usage").await;
        completion.observe_sse_chunk(
            b"data: {\"usage\":{\"prompt_tokens\":155,\"completion_tokens\":7}}\n",
        );
        completion.finish(true);
        assert!(completion.finished_success());
        assert_eq!(
            scheduler.diagnostics().ranks[0].programs[0].context_tokens,
            155
        );
    }

    #[tokio::test]
    async fn missing_engine_prompt_info_discards_synthetic_wire_prompt_count() {
        let (scheduler, completion) = settlement_fixture("no prompt info").await;
        // The producer saw completion tokens but the Engine never reported
        // `prompt_info`; gRPC wire usage contains a synthetic fallback count.
        completion.engine_observer().record_usage(EngineUsage {
            prompt_tokens: None,
            completion_tokens: 7,
        });
        completion.observe_sse_chunk(
            b"data: {\"usage\":{\"prompt_tokens\":155,\"completion_tokens\":7}}\n",
        );
        completion.finish(true);
        assert!(completion.finished_success());
        let snapshot = scheduler.diagnostics();
        assert_eq!(snapshot.ranks[0].programs[0].context_tokens, 100);
    }

    #[tokio::test]
    async fn wire_error_frame_does_not_count_as_a_successful_round() {
        let (_, completion) = settlement_fixture("wire error").await;
        completion
            .observe_sse_chunk(b"data: {\"error\":\"gRPC stream closed before finish_info\"}\n\n");
        completion.finish(true);
        assert!(!completion.finished_success());
    }

    #[tokio::test]
    async fn producer_error_outcome_overrides_body_eof_success() {
        let (_, completion) = settlement_fixture("producer error").await;
        completion.engine_observer().record_error();
        completion.finish(true);
        assert!(!completion.finished_success());
    }

    #[tokio::test]
    async fn anthropic_stream_needs_message_stop_to_succeed() {
        let start = b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5}}}\n\n";
        let delta = b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"message_stop\"}}\n\n";
        let stop = b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
        assert!(matches!(
            StreamEnd::for_http_route("/v1/messages"),
            StreamEnd::AnthropicMessageStop
        ));

        // A clean EOF after content but before message_stop is a truncated round.
        let (_, truncated) = settlement_fixture("truncated anthropic").await;
        truncated.observe_sse_chunk(start);
        truncated.observe_sse_chunk(delta);
        truncated.finish_http_stream(true, StreamEnd::AnthropicMessageStop);
        assert!(!truncated.finished_success());

        // `[DONE]` is not Anthropic's terminal event either.
        let (_, done_only) = settlement_fixture("done only").await;
        done_only.observe_sse_chunk(start);
        done_only.observe_sse_chunk(b"data: [DONE]\n\n");
        done_only.finish_http_stream(true, StreamEnd::AnthropicMessageStop);
        assert!(!done_only.finished_success());

        let (_, complete) = settlement_fixture("complete anthropic").await;
        complete.observe_sse_chunk(start);
        complete.observe_sse_chunk(delta);
        complete.observe_sse_chunk(&stop[..20]);
        complete.observe_sse_chunk(&stop[20..]);
        complete.finish_http_stream(true, StreamEnd::AnthropicMessageStop);
        assert!(complete.finished_success());

        // A `message_stop` cut off before its blank line is a truncated round.
        let (_, unterminated) = settlement_fixture("unterminated anthropic").await;
        unterminated.observe_sse_chunk(start);
        unterminated.observe_sse_chunk(delta);
        unterminated.observe_sse_chunk(&stop[..stop.len() - 1]);
        unterminated.finish_http_stream(true, StreamEnd::AnthropicMessageStop);
        assert!(!unterminated.finished_success());

        // A `message_stop` field joined with a stray field is not valid JSON;
        // the client cannot decode a terminal event, so the round is truncated.
        let (_, undecodable) = settlement_fixture("undecodable anthropic").await;
        undecodable.observe_sse_chunk(start);
        undecodable.observe_sse_chunk(delta);
        undecodable.observe_sse_chunk(
            b"event: message_stop\ndata: {\"type\":\"message_stop\"}\ndata: }\n\n",
        );
        undecodable.finish_http_stream(true, StreamEnd::AnthropicMessageStop);
        assert!(!undecodable.finished_success());

        // The Anthropic SDK ignores unnamed and `ping` events, so a matching
        // payload in either does not end an otherwise truncated round.
        for frame in [
            &b"data: {\"type\":\"message_stop\"}\n\n"[..],
            &b"event: ping\ndata: {\"type\":\"message_stop\"}\n\n"[..],
        ] {
            let (_, misnamed) = settlement_fixture("misnamed anthropic").await;
            misnamed.observe_sse_chunk(start);
            misnamed.observe_sse_chunk(delta);
            misnamed.observe_sse_chunk(frame);
            misnamed.finish_http_stream(true, StreamEnd::AnthropicMessageStop);
            assert!(!misnamed.finished_success());
        }
    }

    #[tokio::test]
    async fn anthropic_message_stop_uses_client_sse_framing() {
        let start = b"event: message_start\ndata: {\"type\":\"message_start\"}\n\n";
        let settle = |chunks: Vec<Vec<u8>>| async move {
            let (_, completion) = settlement_fixture("anthropic framing").await;
            completion.observe_sse_chunk(start);
            for chunk in chunks {
                completion.observe_sse_chunk(&chunk);
            }
            completion.finish_http_stream(true, StreamEnd::AnthropicMessageStop);
            completion.finished_success()
        };
        // A bare CR ends a line, and a CRLF may be split across chunks.
        assert!(
            settle(vec![
                b"event: message_stop\rdata: {\"type\":\"message_stop\"}\r\r".to_vec()
            ])
            .await
        );
        assert!(
            settle(vec![
                b"event: message_stop\r\ndata: {\"type\":\"message_stop\"}\r".to_vec(),
                b"\n\r".to_vec(),
                b"\n".to_vec(),
            ])
            .await
        );
        // A whitespace-only line is not the blank line that ends an event.
        assert!(
            !settle(vec![
                b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n \n".to_vec()
            ])
            .await
        );
        // A line that starts with a space is not a `data:` field.
        assert!(
            !settle(vec![
                b"event: message_stop\n data: {\"type\":\"message_stop\"}\n\n".to_vec()
            ])
            .await
        );
    }

    #[tokio::test]
    async fn error_free_stream_still_succeeds() {
        let (_, completion) = settlement_fixture("clean stream").await;
        completion.observe_sse_chunk(b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n");
        completion.finish(true);
        assert!(completion.finished_success());
    }

    #[tokio::test]
    async fn a_stale_completion_cannot_teach_the_estimator_after_target_reuse() {
        let (scheduler, stale) = settlement_fixture("old request").await;
        let target = scheduler.targets("model");
        assert_eq!(target.len(), 1);
        scheduler.sync_targets("model", &[]);
        scheduler.sync_targets("model", &target);
        assert!(!scheduler.dispatch_is_current(stale.dispatch()));
        let identity = ProgramIdentity::from_request(
            None,
            Some(&serde_json::json!({"vllm_xargs":{"agentic_context":{
                "program_id":"observer","expected_resume":true
            }}})),
            Some("model"),
        )
        .unwrap()
        .unwrap();
        let current = scheduler
            .acquire(identity, 110, &target, None)
            .await
            .unwrap();
        let estimator = stale.inner.token_estimator.clone();
        assert!(estimator.diagnostics().is_empty());
        stale.observe_json(br#"{"usage":{"prompt_tokens":4096,"completion_tokens":1}}"#);
        stale.finish(true);
        assert!(
            estimator.diagnostics().is_empty(),
            "retired dispatch calibrated a live pool"
        );
        assert!(!stale.finished_success());
        assert!(scheduler.dispatch_is_current(&current));
        scheduler.complete(&current, true, true, None, None);
    }

    #[tokio::test]
    async fn accepted_completion_updates_feedback_exactly_once() {
        let (_, completion) = settlement_fixture("accepted").await;
        let estimator = completion.inner.token_estimator.clone();
        completion.observe_json(br#"{"usage":{"prompt_tokens":9}}"#);
        completion.finish(true);
        assert!(completion.finished_success());
        let sample = || {
            estimator
                .estimate(
                    TokenEstimateScope::new("model", "/v1/chat/completions"),
                    &"x".repeat(4000),
                )
                .0
        };
        let before = sample();
        assert!(before > 1000);
        completion.finish(true);
        assert_eq!(sample(), before);
    }

    #[tokio::test]
    async fn only_one_pd_restart_is_allowed_before_output_or_finish() {
        use crate::program_core::BackendObservation;
        use std::time::Duration;
        let mut config = ProgramSchedulerConfig {
            pd_mode: true,
            metrics_interval: Duration::from_secs(30),
            ..Default::default()
        };
        config.progress_ttl.token_capacity = Some(10000);
        config.progress_ttl.enable_batch_gain_admission = false;
        let scheduler = Arc::new(ProgramScheduler::new(config));
        let targets = [ProgramTarget {
            id: "d".into(),
            base_url: "http://d".into(),
            dp_rank: None,
        }];
        scheduler.sync_targets("model", &targets);
        scheduler.apply_observations(
            scheduler.begin_observation(&targets),
            [BackendObservation {
                target_id: "d".into(),
                base_url: "http://d".into(),
                dp_rank: None,
                kv_cache_usage: Some(0.0),
                running_requests: Some(0),
                waiting_requests: Some(0),
                observed_at: Instant::now(),
            }],
        );
        for id in ["retry", "stream", "finished"] {
            let identity = ProgramIdentity::from_request(
                None,
                Some(&serde_json::json!({"vllm_xargs":{"agentic_context":{
                    "program_id":id,"expected_resume":false
                }}})),
                Some("model"),
            )
            .unwrap()
            .unwrap();
            let d = scheduler
                .acquire(identity, 100, &targets, None)
                .await
                .unwrap();
            let estimator = Arc::new(MomentumTokenEstimator::default());
            let (_, calibration) =
                estimator.estimate(TokenEstimateScope::new("model", "/v1/completions"), "a");
            let turn = ProgramCompletion::new(scheduler.clone(), d, estimator, calibration);
            match id {
                "retry" => {
                    let retry = turn.restart_pd_attempt().expect("explicit local refusal");
                    assert_eq!(
                        retry.request_arrived_at(),
                        turn.dispatch().request_arrived_at()
                    );
                    assert!(!scheduler.dispatch_is_current(turn.dispatch()));
                    assert!(scheduler.dispatch_is_current(&retry));
                    assert!(turn.clone().restart_pd_attempt().is_none());
                    assert!(scheduler.dispatch_is_current(&retry));
                }
                "stream" => {
                    turn.observe_sse_chunk(b"data: first output\n\n");
                    assert!(turn.restart_pd_attempt().is_none());
                    assert!(scheduler.dispatch_is_current(turn.dispatch()));
                }
                _ => {
                    turn.finish(false);
                    assert!(turn.restart_pd_attempt().is_none());
                }
            }
            turn.finish(false);
            assert_eq!(
                scheduler.diagnostics().ranks[0].router_in_flight_requests,
                0
            );
        }
    }

    async fn settlement_fixture(input: &str) -> (Arc<ProgramScheduler>, ProgramCompletion) {
        let scheduler = Arc::new(ProgramScheduler::new(ProgramSchedulerConfig::default()));
        let target = ProgramTarget {
            id: "rank-0".into(),
            base_url: "http://worker".into(),
            dp_rank: None,
        };
        let identity = ProgramIdentity::from_request(
            None,
            Some(&serde_json::json!({"vllm_xargs":{"agentic_context":{
                "program_id":"observer","expected_resume":true
            }}})),
            Some("model"),
        )
        .unwrap()
        .unwrap();
        let dispatch = scheduler
            .acquire(
                identity,
                crate::program_core::ContextTokens::estimated(100),
                std::slice::from_ref(&target),
                None,
            )
            .await
            .unwrap();
        let estimator = Arc::new(MomentumTokenEstimator::default());
        let (_, calibration) = estimator.estimate(
            TokenEstimateScope::new("model", "/v1/chat/completions"),
            input,
        );
        let completion =
            ProgramCompletion::new(scheduler.clone(), dispatch, estimator, calibration);
        (scheduler, completion)
    }
}
