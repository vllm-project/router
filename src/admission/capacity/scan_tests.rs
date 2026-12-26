#![cfg(all(test, feature = "cpu", feature = "ready"))]

//! Compare the pooled prefilter with independent single-rank commit checks.
use super::*;
use crate::admission::{ContextTokens, ProgramSchedulerConfig, ProgramTarget, RequestSample};
use serde_json::json;
use std::sync::Arc;
use std::time::Duration;

fn identity(id: &str) -> ProgramIdentity {
    ProgramIdentity::from_request(
        None,
        Some(&json!({"vllm_xargs":{"agentic_context":{"program_id":id,"expected_resume":true}}})),
        Some("pool"),
    )
    .unwrap()
    .unwrap()
}

#[test]
fn pooled_prefilter_matches_independent_rank_checks() {
    for (pd_mode, exclusive, growth, batch_gain) in [
        (false, false, 0, false),
        (false, false, 200, false),
        (false, false, 200, true),
        (true, false, 0, false),
        (true, true, 0, false),
        (true, true, 200, true),
    ] {
        let mut config = ProgramSchedulerConfig {
            capacity_first_binding: true,
            pd_mode,
            pd_exclusive_capacity_accounting: exclusive,
            max_active_programs_per_target: 3,
            admission_waiting_request_threshold: 2,
            metrics_interval: Duration::from_secs(10),
            ..Default::default()
        };
        config.progress_ttl.token_capacity = Some(1000);
        config.progress_ttl.low_watermark_ratio = 0.9;
        config.progress_ttl.decode_buffer_tokens = 10;
        config.progress_ttl.stats_window_size = 1;
        config.progress_ttl.enable_batch_gain_admission = batch_gain;
        let ledger = Admission::new(config);
        let ranks = ["active", "busy", "empty", "missing", "stale"].map(|id| ProgramTarget {
            id: id.into(),
            base_url: id.into(),
            dp_rank: None,
        });
        ledger
            .transaction()
            .update_targets("pool", Arc::from(ranks))
            .unwrap();
        let now = Instant::now();
        for (rank, usage, waiting) in [
            ("active", 0.15, 0),
            ("busy", 0.03, 2),
            ("empty", 0.0, 0),
            ("stale", 0.99, 2),
        ] {
            let mut state = ledger.state.lock();
            let observation = state.observations.get_mut(rank).unwrap();
            observation.kv_cache_usage = Some(usage);
            observation.estimated_active_program_tokens = Some(usage * 1000.);
            observation.waiting_requests = Some(waiting);
            observation.observed_at = Some(if rank == "stale" {
                now - Duration::from_secs(60)
            } else {
                now
            });
        }
        let retain = |id| {
            ledger
                .arrive(identity(id), ContextTokens::estimated(100), None)
                .register(None)
                .unwrap()
        };
        let first = retain("first");
        let task = first.binding_task().unwrap().unwrap();
        assert!(ledger.transaction().commit_binding(&task, "active"));
        let second = retain("second");
        ledger
            .state
            .lock()
            .rank_factors
            .get_mut("active")
            .unwrap()
            .push_request(
                RequestSample {
                    prompt_tokens: 100,
                    completion_tokens: 10,
                    cached_prompt_tokens: 0,
                    context_growth_tokens: Some(growth),
                    e2e_seconds: 100.,
                    decode_seconds: Some(100.),
                    queue_seconds: 0.,
                    rounds_since_ttl_pause: 1,
                    finished_at: now,
                },
                1,
            );
        let task = second.binding_task().unwrap().unwrap();
        let state = ledger.state.lock();
        let mut baseline = ledger.binding_candidates(&state, &identity("second"), now);
        baseline.retain_mut(|candidate| {
            candidate.immediately_admissible = ledger
                .capacity_plan(
                    &state,
                    second.handle().program(),
                    &candidate.target_id,
                    now,
                    None,
                )
                .is_some();
            candidate.immediately_admissible
        });
        assert_eq!(task.candidates(), baseline);
        let accepted = task
            .candidates()
            .iter()
            .map(|c| c.target_id.as_str())
            .collect::<Vec<_>>();
        let mut expected = vec!["empty"];
        if growth == 0 || (!pd_mode && batch_gain) {
            expected.insert(0, "active");
            let plan = ledger
                .capacity_plan(&state, second.handle().program(), "active", now, None)
                .unwrap();
            assert_eq!(plan.batch_gain, growth != 0);
            assert_eq!(plan.used_tokens, if exclusive { 150. } else { 260. });
        }
        if !pd_mode {
            expected.extend(["missing", "stale"]);
        }
        assert_eq!(accepted, expected);
        if !expected.contains(&"active") {
            // A forced cold head may use the growth reserve. The pooled
            // prefilter, projection and final commit must agree on this.
            drop(state);
            ledger
                .state
                .lock()
                .decisions
                .get_mut(second.handle().program())
                .unwrap()
                .force_resume_deadline = Some(now);
            let forced = second.binding_task().unwrap().unwrap();
            assert!(!forced
                .candidates()
                .iter()
                .any(|rank| rank.target_id == "busy"));
            assert!(ledger.transaction().commit_binding(&forced, "active"));
        }
    }
}
