//! Placement for colocated workers. Input preparation and reservation
//! lifetimes stay with the caller, including across retries.
use super::{
    cache_aware_policy, get_healthy_worker_indices, kv_aware_ops, select_with_kv_observation,
    select_with_kv_observation_and_history, AffinityKey, CompletionHistoryRequest,
    HistoryObservation, KvRequestTokens, LoadBalancingPolicy, ObservedKvSelection,
    QualifiedKvInput, RequestHeaders, SelectionIdentity,
};
use crate::core::Worker;
use crate::session_affinity::{PinRequest, SessionAffinity, SessionCounts};
use std::borrow::Cow;
use std::sync::Arc;

pub(crate) struct SelectedWorker {
    pub worker: Arc<dyn Worker>,
    pub kv_receipt: Option<ObservedKvSelection>,
    pub history: Option<HistoryObservation>,
}

/// Materialize routing text only when the selected placement path uses it.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum LegacyText {
    Request,
    CacheKey,
    ToolChatFallback,
}

pub(crate) struct RegularRequest<'a> {
    pub policy: &'a dyn LoadBalancingPolicy,
    pub history: Option<&'a CompletionHistoryRequest>,
    pub model_id: Option<&'a str>,
    pub tokens: KvRequestTokens<'a>,
    pub lora_name: Option<&'a str>,
    pub cache_salt: Option<&'a str>,
    pub affinity_key: Option<&'a AffinityKey>,
    pub cache_read_fallback: Option<&'static str>,
}

impl RegularRequest<'_> {
    fn input<'a>(&'a self, eligibility: Option<&'a [bool]>) -> QualifiedKvInput<'a> {
        QualifiedKvInput {
            tokens: self.tokens,
            eligibility,
            cache_read_fallback: self.cache_read_fallback,
        }
    }

    /// Program admission already chose the target. A missing KV receipt is
    /// not a reason to consult a pin or route to a different worker.
    pub fn bound(&self, worker: Arc<dyn Worker>, eligibility: Option<&[bool]>) -> SelectedWorker {
        let kv_receipt = kv_aware_ops(self.policy).and_then(|_| {
            select_with_kv_observation(
                self.policy,
                std::slice::from_ref(&worker),
                self.input(eligibility),
                self.lora_name,
                self.cache_salt,
                self.affinity_key,
                &[],
            )
        });
        SelectedWorker {
            worker,
            kv_receipt,
            history: None,
        }
    }

    pub fn select<'a>(
        &self,
        available: &[Arc<dyn Worker>],
        eligibility: Option<&[bool]>,
        excluded: &[String],
        pin: Option<&SessionAffinity>,
        session_key: Option<&str>,
        legacy_input: impl FnOnce(LegacyText) -> (Option<Cow<'a, str>>, Option<RequestHeaders>),
    ) -> Option<SelectedWorker> {
        if available.is_empty() {
            return None;
        }

        // Pins and KV-aware selection handle their own exclusions. For a
        // plain cache-aware retry, rank only untried workers until every
        // available worker has failed this request.
        let untried;
        let available =
            if !excluded.is_empty() && pin.is_none() && cache_aware_policy(self.policy).is_some() {
                untried = available
                    .iter()
                    .filter(|worker| !excluded.iter().any(|url| url == worker.url()))
                    .cloned()
                    .collect::<Vec<_>>();
                if untried.iter().any(|worker| worker.is_available()) {
                    untried.as_slice()
                } else {
                    available
                }
            } else {
                available
            };

        let index = if let Some(affinity) = pin {
            // Prepare the cache-aware prompt once so a sticky hit can record
            // it without ranking again. Bind and miss still go through first_pick.
            let prepared = cache_aware_policy(self.policy).and_then(|cache| {
                cache.prepare_selection(
                    available,
                    self.tokens,
                    self.model_id,
                    self.lora_name,
                    self.cache_salt,
                )
            });
            let (index, _) = affinity.select(
                self.policy,
                PinRequest {
                    key: session_key,
                    registered: available,
                    candidates: available,
                    excluded,
                    stage: "regular",
                    hold: None,
                },
                |skip| {
                    self.first_pick(available, skip, excluded, None, || {
                        legacy_input(LegacyText::Request)
                    })
                },
                |_| prepared.as_ref(),
            )?;
            index
        } else if kv_aware_ops(self.policy).is_some() {
            // A retry exclusion must not rewrite a still-valid binding.
            let (receipt, prediction, history, trace) = select_with_kv_observation_and_history(
                self.policy,
                available,
                self.input(eligibility),
                SelectionIdentity {
                    lora_name: self.lora_name,
                    cache_salt: self.cache_salt,
                    affinity_key: self.affinity_key,
                },
                excluded,
                self.history,
            )?;
            return Some(SelectedWorker {
                worker: available.get(receipt.worker_index)?.clone(),
                kv_receipt: Some((receipt, prediction, trace)),
                history,
            });
        } else {
            self.pick(available, legacy_input)?
        };
        Some(SelectedWorker {
            worker: available.get(index)?.clone(),
            kv_receipt: None,
            history: None,
        })
    }

    fn pick<'a>(
        &self,
        workers: &[Arc<dyn Worker>],
        legacy_input: impl FnOnce(LegacyText) -> (Option<Cow<'a, str>>, Option<RequestHeaders>),
    ) -> Option<usize> {
        if let Some(cache) = cache_aware_policy(self.policy) {
            if matches!(self.tokens, KvRequestTokens::PerWorker(inputs) if inputs.is_empty()) {
                if let (Some(key), _) = legacy_input(LegacyText::ToolChatFallback) {
                    return cache.select_worker_with_tool_chat_prefix(workers, &key, self.model_id);
                }
            }
            cache.select_worker_with_inputs(
                workers,
                self.tokens,
                self.model_id,
                self.lora_name,
                self.cache_salt,
                "regular",
            )
        } else {
            let (text, headers) = legacy_input(if self.policy.needs_cache_routing_key() {
                LegacyText::CacheKey
            } else {
                LegacyText::Request
            });
            self.policy
                .select_worker_with_headers(workers, text.as_deref(), headers.as_ref())
        }
    }

    fn first_pick<'a>(
        &self,
        available: &[Arc<dyn Worker>],
        skip: &[String],
        retry: &[String],
        counts: Option<&SessionCounts>,
        legacy_input: impl FnOnce() -> (Option<Cow<'a, str>>, Option<RequestHeaders>),
    ) -> Option<usize> {
        // Once every healthy worker has failed this request, retry them all.
        // Soft avoidance is not a retry failure: if it emptied the healthy
        // set, rank again with only the retry list so a failed worker stays
        // closed and the pin can still be chosen.
        let healthy = get_healthy_worker_indices(available);
        let every_healthy_failed = healthy
            .iter()
            .all(|&idx| retry.iter().any(|item| item == available[idx].url()));
        // Cache-aware and load ranking never read legacy text. Soft avoidance
        // can rank twice, so materialize that text only on the first plain pick.
        let mut legacy_input = Some(legacy_input);
        let mut legacy = None;
        let mut rank = |skip: &[String]| {
            let allowed = |url: &str| !skip.iter().any(|item| item == url);
            if let Some(counts) = counts.filter(|_| self.policy.ranks_by_load()) {
                let loads: Vec<_> = healthy
                    .iter()
                    .copied()
                    .filter(|&idx| allowed(available[idx].url()))
                    .map(|idx| (idx, counts.get(available[idx].as_ref())))
                    .collect();
                return self.policy.select_by_loads(available, &loads);
            }
            if cache_aware_policy(self.policy).is_none() && legacy.is_none() {
                legacy = Some(legacy_input.take().expect("legacy input")());
            }
            let pick = |workers: &[Arc<dyn Worker>]| {
                if let Some(cache) = cache_aware_policy(self.policy) {
                    return cache.select_worker_with_inputs(
                        workers,
                        self.tokens,
                        self.model_id,
                        self.lora_name,
                        self.cache_salt,
                        "regular",
                    );
                }
                let (text, headers) = legacy.as_ref().expect("legacy input");
                self.policy
                    .select_worker_with_headers(workers, text.as_deref(), headers.as_ref())
            };
            if skip.is_empty() {
                return pick(available);
            }
            let candidates: Vec<_> = available
                .iter()
                .enumerate()
                .filter(|(_, worker)| allowed(worker.url()))
                .map(|(idx, _)| idx)
                .collect();
            if candidates.is_empty() {
                return None;
            }
            let subset: Vec<_> = candidates
                .iter()
                .map(|&idx| Arc::clone(&available[idx]))
                .collect();
            let chosen = pick(&subset)?;
            candidates.get(chosen).copied()
        };
        if every_healthy_failed {
            return rank(&[]);
        }
        rank(skip).or_else(|| (skip != retry).then(|| rank(retry)).flatten())
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};
    use crate::policies::RoundRobinPolicy;

    #[test]
    fn plain_and_session_picks_request_only_their_own_legacy_text() {
        // The built-in cache-aware policy consumes tokens and bypasses legacy text.
        #[derive(Debug)]
        struct TextPolicy;
        impl LoadBalancingPolicy for TextPolicy {
            fn name(&self) -> &'static str {
                "text"
            }
            fn needs_cache_routing_key(&self) -> bool {
                true
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
            fn select_worker_with_headers(
                &self,
                _: &[Arc<dyn Worker>],
                text: Option<&str>,
                _: Option<&RequestHeaders>,
            ) -> Option<usize> {
                match text? {
                    "cache" => Some(0),
                    "request" => Some(1),
                    _ => None,
                }
            }
        }
        let workers: Vec<Arc<dyn Worker>> = (0..2)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://w{i}"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();
        let request = RegularRequest {
            history: None,
            policy: &TextPolicy,
            model_id: None,
            tokens: KvRequestTokens::Shared(None),
            lora_name: None,
            cache_salt: None,
            affinity_key: None,
            cache_read_fallback: None,
        };
        let pin = SessionAffinity::hard(60);
        let pick = |pin, key| {
            request
                .select(&workers, None, &[], pin, key, |kind| {
                    let text = match kind {
                        LegacyText::CacheKey => "cache",
                        LegacyText::Request => "request",
                        LegacyText::ToolChatFallback => unreachable!(),
                    };
                    (Some(Cow::Borrowed(text)), None)
                })
                .unwrap()
                .worker
        };
        assert_eq!(pick(None, None).url(), workers[0].url());
        assert_eq!(pick(Some(&pin), None).url(), workers[1].url());
        assert_eq!(pick(Some(&pin), Some("turn")).url(), workers[1].url());
        let hit = request
            .select(&workers, None, &[], Some(&pin), Some("turn"), |_| {
                panic!("a sticky hit must not materialize either text")
            })
            .unwrap();
        assert_eq!(hit.worker.url(), workers[1].url());
    }

    #[test]
    fn cache_retry_excludes_failed_worker_until_exhaustion() {
        let policy =
            crate::policies::CacheAwarePolicy::with_config(crate::policies::CacheAwareConfig {
                eviction_interval_secs: 0,
                ..Default::default()
            });
        let workers: Vec<Arc<dyn Worker>> = (0..2)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://w{i}:8000"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();
        let request = RegularRequest {
            history: None,
            policy: &policy,
            model_id: Some("model"),
            tokens: KvRequestTokens::Shared(Some(&[42; 1024])),
            lora_name: None,
            cache_salt: None,
            affinity_key: None,
            cache_read_fallback: None,
        };
        let pick = |pool: &[Arc<dyn Worker>], excluded: &[String]| {
            request
                .select(pool, None, excluded, None, None, |_| unreachable!())
                .unwrap()
                .worker
        };
        for w in &workers {
            pick(std::slice::from_ref(w), &[]);
        }
        // Without retry exclusion, both picks must prefer the less loaded worker.
        workers[1].increment_load();
        let first = pick(&workers, &[]);
        assert_eq!(first.url(), workers[0].url());
        let second = pick(&workers, &[first.url().to_owned()]);
        assert_eq!(second.url(), workers[1].url());
        let all = [first.url().to_owned(), second.url().to_owned()];
        let retried = pick(&workers, &all);
        assert!(all.iter().any(|url| url == retried.url()));

        second.set_healthy(false);
        assert_eq!(pick(&workers, &all[..1]).url(), first.url());
    }

    #[test]
    fn bound_worker_and_retry_leave_the_session_pin_intact() {
        let workers: Vec<Arc<dyn Worker>> = (0..2)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://w{i}:8000"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();
        let affinity = SessionAffinity::hard(60);
        let policy = RoundRobinPolicy::new();
        let request = RegularRequest {
            history: None,
            policy: &policy,
            model_id: None,
            tokens: KvRequestTokens::Shared(None),
            lora_name: None,
            cache_salt: None,
            affinity_key: None,
            cache_read_fallback: None,
        };
        let pick = |excluded: &[String]| {
            request
                .select(
                    &workers,
                    None,
                    excluded,
                    Some(&affinity),
                    Some("turn"),
                    |_| (None, None),
                )
                .unwrap()
                .worker
        };

        let first = pick(&[]);
        assert_eq!(first.url(), workers[0].url());
        let bound = request.bound(workers[1].clone(), None);
        assert_eq!(bound.worker.url(), workers[1].url());
        assert!(bound.kv_receipt.is_none());
        assert_eq!(pick(&[first.url().to_owned()]).url(), workers[1].url());
        assert_eq!(pick(&[]).url(), first.url());
        assert_eq!(affinity.active_sessions(&*workers[0]), 1);
        assert_eq!(affinity.active_sessions(&*workers[1]), 0);
        assert_eq!(policy.select_worker(&workers, None), Some(0));
    }

    fn regular_workers(prefix: &str, count: usize) -> Vec<Arc<dyn Worker>> {
        (0..count)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://{prefix}{i}:8000"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect()
    }

    fn regular_request<'a>(policy: &'a RoundRobinPolicy) -> RegularRequest<'a> {
        RegularRequest {
            history: None,
            policy,
            model_id: None,
            tokens: KvRequestTokens::Shared(None),
            lora_name: None,
            cache_salt: None,
            affinity_key: None,
            cache_read_fallback: None,
        }
    }

    #[test]
    fn soft_same_worker_records_one_policy_decision() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let policy = RoundRobinPolicy::new();
        let workers = regular_workers("soft", 3);
        let affinity = SessionAffinity::soft(7200);
        let request = regular_request(&policy);
        let decisions = |rendered: &str| -> u64 {
            rendered
                .lines()
                .filter(|line| line.starts_with("vllm_router_policy_decisions_total{"))
                .map(|line| {
                    line.split_whitespace()
                        .last()
                        .unwrap_or("0")
                        .parse::<f64>()
                        .unwrap_or(0.0) as u64
                })
                .sum()
        };
        metrics::with_local_recorder(&recorder, || {
            let pinned = request
                .select(&workers, None, &[], Some(&affinity), Some("s"), |_| {
                    (None, None)
                })
                .unwrap()
                .worker;
            for _ in 0..5 {
                pinned.increment_load();
            }
            let failed = workers
                .iter()
                .find(|worker| worker.url() != pinned.url())
                .unwrap();
            let unhealthy = workers
                .iter()
                .find(|worker| worker.url() != pinned.url() && worker.url() != failed.url())
                .unwrap();
            unhealthy.set_healthy(false);
            let before = decisions(&recorder.handle().render());
            let stayed = request
                .select(
                    &workers,
                    None,
                    &[failed.url().to_string()],
                    Some(&affinity),
                    Some("s"),
                    |_| (None, None),
                )
                .unwrap()
                .worker;
            assert_eq!(stayed.url(), pinned.url());
            assert_eq!(decisions(&recorder.handle().render()) - before, 1);
        });
    }

    #[test]
    fn soft_avoidance_does_not_reopen_a_failed_worker() {
        let policy = RoundRobinPolicy::new();
        let workers = regular_workers("retry", 3);
        let affinity = SessionAffinity::soft(7200);
        let request = regular_request(&policy);
        let pinned = request
            .select(&workers, None, &[], Some(&affinity), Some("s"), |_| {
                (None, None)
            })
            .unwrap()
            .worker;
        for _ in 0..5 {
            pinned.increment_load();
        }
        let failed = workers
            .iter()
            .find(|worker| worker.url() != pinned.url() && worker.is_healthy())
            .unwrap();
        let unhealthy = workers
            .iter()
            .find(|worker| worker.url() != pinned.url() && worker.url() != failed.url())
            .unwrap();
        unhealthy.set_healthy(false);
        let stayed = request
            .select(
                &workers,
                None,
                &[failed.url().to_string()],
                Some(&affinity),
                Some("s"),
                |_| (None, None),
            )
            .unwrap()
            .worker;
        assert_eq!(stayed.url(), pinned.url());
    }
}
