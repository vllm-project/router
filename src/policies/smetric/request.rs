//! Per-request lifecycle guard for SMetric.
//!
//! Owns one prefill-work reservation, an incremental HTTP SSE first-token
//! observer, a deferred prefix-tree commit payload, and an optional
//! non-streaming prefill release timer holding only a `Weak` reference.

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[cfg(all(test, feature = "cpu", feature = "ready"))]
use std::sync::atomic::AtomicU64;

use parking_lot::Mutex;

use super::observe::{FirstTokenObserver, Observation};
use super::state::WorkerState;
use crate::policies::PolicyRequestGuard;

pub(super) struct GuardInner {
    state: Arc<WorkerState>,
    admitted_epoch: u64,
    pub(super) work: u64,
    started: Instant,
    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    test_backdate_ns: AtomicU64,
    pub(super) sample_rate: bool,
    is_streaming: bool,
    pub(super) estimated_prefill: Option<Duration>,
    work_released: AtomicBool,
    settled: AtomicBool,
    observer: Mutex<FirstTokenObserver>,
    commit_text: Mutex<Option<String>>,
    pub(super) timer: Mutex<Option<tokio::task::AbortHandle>>,
}

impl fmt::Debug for GuardInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GuardInner")
            .field("tenant", &self.state.tenant)
            .field("admitted_epoch", &self.admitted_epoch)
            .field("work", &self.work)
            .field("is_streaming", &self.is_streaming)
            .field("work_released", &self.work_released.load(Ordering::Relaxed))
            .field("settled", &self.settled.load(Ordering::Relaxed))
            .field(
                "has_commit_text",
                &self.commit_text.try_lock().map(|g| g.is_some()),
            )
            .finish()
    }
}

impl GuardInner {
    fn elapsed(&self) -> Duration {
        let base = self.started.elapsed();
        #[cfg(all(test, feature = "cpu", feature = "ready"))]
        {
            base + Duration::from_nanos(self.test_backdate_ns.load(Ordering::Acquire))
        }
        #[cfg(not(all(test, feature = "cpu", feature = "ready")))]
        {
            base
        }
    }

    fn abort_timer(&self) {
        if let Some(handle) = self.timer.lock().take() {
            handle.abort();
        }
    }

    fn release_pending(&self, sample_ttft: bool) {
        if self.work_released.swap(true, Ordering::AcqRel) {
            return;
        }
        self.state.release_pending(self.work);
        if sample_ttft && self.sample_rate && self.work > 0 {
            self.state.record_rate_sample(self.work, self.elapsed());
        }
    }

    /// Invoked by the non-streaming release timer: releases pending prefill work
    /// without sampling TTFT, without touching worker load, and without committing
    /// the prefix tree (the commit remains deferred until `on_complete(true)`).
    fn release_pending_only(&self) {
        if self.settled.load(Ordering::Acquire) {
            return;
        }
        self.release_pending(false);
    }

    fn commit_deferred(&self) {
        let Some(scoped_text) = self.commit_text.lock().take() else {
            return;
        };
        // Commit lock is released before acquiring `retired` / `Tree::insert`.
        self.state.commit_prefix(self.admitted_epoch, &scoped_text);
    }

    fn finish_prefill(&self, sample_ttft: bool, commit: bool) {
        if self.settled.swap(true, Ordering::AcqRel) {
            return;
        }
        self.abort_timer();
        self.release_pending(sample_ttft);
        if commit {
            self.commit_deferred();
        } else {
            let _ = self.commit_text.lock().take();
        }
    }
}

/// Request-scoped lifecycle guard returned by [`super::SMetricPolicy`].
#[derive(Debug)]
pub(super) struct SMetricGuard {
    pub(super) inner: Arc<GuardInner>,
}

impl SMetricGuard {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        state: Arc<WorkerState>,
        admitted_epoch: u64,
        work: u64,
        sample_rate: bool,
        is_prompt_echo: bool,
        is_streaming: bool,
        estimated_prefill: Option<Duration>,
        commit_text: Option<String>,
    ) -> Self {
        state.reserve_pending(work);
        Self {
            inner: Arc::new(GuardInner {
                state,
                admitted_epoch,
                work,
                started: Instant::now(),
                #[cfg(all(test, feature = "cpu", feature = "ready"))]
                test_backdate_ns: AtomicU64::new(0),
                // Prompt echo chunks are not generated tokens, so never sample TTFT.
                sample_rate: sample_rate && !is_prompt_echo,
                is_streaming,
                estimated_prefill,
                work_released: AtomicBool::new(false),
                settled: AtomicBool::new(false),
                observer: Mutex::new(FirstTokenObserver::new(is_prompt_echo)),
                commit_text: Mutex::new(commit_text),
                timer: Mutex::new(None),
            }),
        }
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(super) fn backdate_for_test(&self, delta: Duration) {
        self.inner.test_backdate_ns.fetch_add(
            delta.as_nanos().min(u64::MAX as u128) as u64,
            Ordering::AcqRel,
        );
    }
}

impl PolicyRequestGuard for SMetricGuard {
    fn on_stream_chunk(&self, chunk: &[u8]) {
        if self.inner.settled.load(Ordering::Acquire) {
            return;
        }
        let obs = self.inner.observer.lock().observe(chunk);
        match obs {
            Observation::None => {}
            Observation::Output => self.inner.finish_prefill(true, true),
            Observation::Done => self.inner.finish_prefill(false, true),
            Observation::Error => self.inner.finish_prefill(false, false),
        }
    }

    fn on_first_output(&self) {
        self.inner.finish_prefill(true, true);
    }

    fn on_non_streaming_dispatch(&self) {
        let Some(duration) = self.inner.estimated_prefill else {
            return;
        };
        if self.inner.settled.load(Ordering::Acquire) {
            return;
        }
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let mut timer = self.inner.timer.lock();
        if self.inner.settled.load(Ordering::Acquire) {
            return;
        }
        let weak = Arc::downgrade(&self.inner);
        let abort = handle
            .spawn(async move {
                tokio::time::sleep(duration).await;
                if let Some(inner) = weak.upgrade() {
                    inner.release_pending_only();
                }
            })
            .abort_handle();
        if let Some(prev) = timer.replace(abort) {
            prev.abort();
        }
    }

    fn on_complete(&self, success: bool) {
        if self.inner.settled.load(Ordering::Acquire) {
            return;
        }
        let should_commit = success && !self.inner.is_streaming;
        self.inner.finish_prefill(false, should_commit);
    }
}

impl Drop for SMetricGuard {
    fn drop(&mut self) {
        self.inner.finish_prefill(false, false);
    }
}
