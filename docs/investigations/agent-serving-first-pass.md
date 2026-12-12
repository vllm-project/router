# Agent serving first pass

Local investigation of why a multi-turn agent program waits across later LLM calls. This note records one CPU scheduler probe on the checked-out commit. It does not report GPU job completion, engine queue time, or physical KV residency.

| Field | Value |
| --- | --- |
| Commit | `305549cf2f20e78eb21eb61ee8d7f7520e256e67` (`main`, 2026-12-11) |
| Issues | [vllm-project/router#393](https://github.com/vllm-project/router/issues/393), roadmap item 3 in [#244](https://github.com/vllm-project/router/issues/244) |
| Probe | `program_scheduling::diagnostics::tests::multi_turn_tool_wait_drops_queue_cause_from_snapshot` |
| Result | `cargo test` exit 0. 1 passed, 0 failed, 1677 filtered out, finished in 0.34s. Compile of the test profile took 1m 06s on the rerun. |

Issue 393 is open and assigned to LiangTengwen. Roadmap item 3 names `@warriorsniu`. Open PRs that touch the same area and are not in this commit include KV decision receipts #655, opt-in DP admission #608, and next-turn KV prefetch #524. Merged since the RFC's `develop@57e8617` baseline: PD program scheduling #388, exact input-token facts #460, and workflow return-time TTL #546.

## Architecture map

Program scheduling is opt-in. Requests without the configured identity stay on the normal policy.

```text
HTTP / gRPC request
  -> identity parse (vllm_xargs.agentic_context, or auto headers)
  -> ProgramScheduler::acquire
       RequestPool retain
       rank binding (home target)
       admission / Progress-TTL / optional cross-rank resume
  -> forward to the chosen worker
  -> ProgramScheduler::complete
       usage sample, acting TTL, or pause
  -> GET /scheduling/diagnostics
       live snapshot only
```

Native (non-PD) scheduling lives in `src/program_scheduling/`. PD scheduling is a separate path under `src/routers/http/vllm_pd_router.rs` and is outside this probe. Backend observations are HTTP scrapes of vLLM `/metrics` in `observations.rs`. Mock workers in `tests/rust/common/mock_worker.rs` do not serve `/metrics`.

## Source references

| Concern | Location |
| --- | --- |
| Scheduler entry | `src/program_scheduling/scheduler.rs` |
| Queue and admission | `src/program_scheduling/scheduler_admission.rs` (`commit_admission` clears `queued_at` at line 976) |
| Tool-wait TTL | `src/program_scheduling/scheduler_lifecycle.rs` |
| Cross-rank resume | `src/program_scheduling/scheduler_global.rs` |
| Live snapshot | `src/program_scheduling/diagnostics.rs` |
| Diagnostics route | `src/server.rs` `GET /scheduling/diagnostics` |
| Operator docs | `docs/program_scheduling/program-scheduling.md` |
| Metrics | `vllm_router_agent_aware_queue_wait_seconds` in `src/metrics.rs`. Labels are target ids and bounded enums, not program ids. |

## What is already implemented

On this commit the native scheduler already has program identity, rank binding, a request pool, program-count and token admission, Progress-TTL, explicit `kv_retention_ttl_seconds`, capacity-observation freshness, router-ledger fallback, exact-token facts, and shadow workflow predictions. `/scheduling/diagnostics` shows current program state, placement, `home_target`, `queued_seconds`, TTL, `shared_prefix_tokens`, `observation_fresh`, and `capacity_accounting_source`.

## Candidate gaps

These are gaps relative to RFC 393 issues 3 and 4, not a claim that the scheduler is missing.

1. The diagnostics document is a live snapshot. After `commit_admission`, `queued_seconds` becomes null. The program row no longer says how long that request waited or why the previous rank was held.
2. The snapshot has no candidate list, rejection reasons, route receipt, or critical path splitting router queue, tool wait, and worker time. The probe asserts those JSON fields are absent.
3. A rank rolling average, `avg_router_queue_seconds`, can still show a blend of completed requests. It is not attributed to a program, and it does not separate tool wait from queue wait.
4. Without a fresh `/metrics` scrape, capacity accounting is `router_ledger_missing_observation` and `vllm_kv_cache_usage` is null. `shared_prefix_tokens` can still be filled from usage the caller supplies. That number is not evidence the worker still holds KV.
5. This probe uses one rank, so it cannot show cross-rank migration. `home_target` and `placement` stayed equal. There is no migration log.

KV decision receipts in PR #655 are an open, unmerged change to the KV-aware path. They are not program-scheduling receipts, and `src/kv_decision.rs` is not in this tree.

## Selected experiment

In-process `ProgramScheduler`, one rank, `max_active_programs_per_target = 1`, `global_queue = false`. Two modes: `binding_only` and full admission.

1. Agent turn 1 acquires and stays in flight.
2. A second program arrives. Binding-only admits it during that in-flight turn. Full admission queues it.
3. Turn 1 completes with `kv_retention_ttl_seconds = 0.12` and `cached_prompt_tokens = 40`. The cached count is injected by the test.
4. Full admission sleeps 150 ms, then calls `tick()`. The queued program is admitted and its `queued_seconds` is cleared.
5. Agent turn 2 arrives while the other program is still in flight. Full admission queues it through an injected 80 ms hold, then the other program is terminated.

Binding-only does not sleep for the TTL. Its agent span therefore does not include the 150 ms or 80 ms injections. Compare `competitor_queue_s` and `turn2_queue_s`, not the raw agent spans, when judging the scheduling difference.

No GPU worker is started. No HTTP mock worker is started. Prometheus is not scraped.

## Measured output

Rust 1.95.0, debug `test` profile, one run. These are scheduler delays plus the sleeps the probe inserts. They are not GPU results.

```text
agent-serving-probe mode=binding_only agent_span_s=0.0125 competitor_queue_s=0.0003 turn2_queue_s=0.0003 decision_s=0.0108 injected_tool_ttl_s=0.12 injected_past_ttl_s=0.150 injected_worker_hold_s=0.080 shared_prefix_tokens=40 kv_cache_usage=none observation_fresh=false accounting=router_ledger_missing_observation migrations=0 queued_seconds_during_tool_wait=None queued_seconds_after_admit=Some(None) avg_router_queue_s=0.0016
agent-serving-probe mode=program_admission agent_span_s=0.2379 competitor_queue_s=0.1534 turn2_queue_s=0.0831 decision_s=0.0018 injected_tool_ttl_s=0.12 injected_past_ttl_s=0.150 injected_worker_hold_s=0.080 shared_prefix_tokens=40 kv_cache_usage=none observation_fresh=false accounting=router_ledger_missing_observation migrations=0 queued_seconds_during_tool_wait=Some(Some(0.000520875)) queued_seconds_after_admit=Some(None) avg_router_queue_s=0.0790
```

| Quantity | Binding-only | Full admission | How to read it |
| --- | --- | --- | --- |
| Competitor acquire | 0.0003 s | 0.1534 s | Simulated router queue. Full admission holds the only slot for the 0.12 s acting TTL, then the 150 ms sleep and `tick()` release it. |
| Agent turn 2 acquire | 0.0003 s | 0.0831 s | Simulated router queue. Full admission waits through the injected 80 ms hold of the other program. |
| Agent span until turn 2 dispatch | 0.0125 s | 0.2379 s | Not comparable as job completion time. The binding-only path never sleeps for the TTL. |
| Non-blocked acquire and complete | 0.0108 s | 0.0018 s | One debug sample. Binding-only ran first. This is not a router-overhead result. |
| `queued_seconds` while the second program is waiting, sampled immediately after turn 1 completes | absent | 0.00052 s | The live sample is the age at that instant, not the 0.1534 s the acquire later spent. |
| `queued_seconds` after that program is admitted | null | null | The wait is gone from the program row. |
| Rank `avg_router_queue_seconds` after both programs complete | 0.0016 s | 0.0790 s | Unlabeled average of completed requests. The admission figure matches a blend of the near-zero first turn, the 0.1534 s competitor wait, and the 0.0831 s second turn. |
| Migrations | 0 | 0 | One rank. Placement stayed on `rank-0`. |
| `shared_prefix_tokens` | 40 | 40 | Usage passed into `complete`. |
| `vllm_kv_cache_usage` | null | null | No engine observation. |
| `observation_fresh` | false | false | Missing scrape, not a stale scrape. |
| Capacity source | `router_ledger_missing_observation` | same | Router ledger fallback. |

The acting-TTL assumption held: after turn 1 completed, the agent stayed `active` / `acting` with TTL remaining above 50 ms, and the second program stayed queued until the TTL elapsed.

## Test command

```bash
cd /Users/alex/git/vllm-project/router
export RUSTUP_TOOLCHAIN=1.95.0
export CARGO_TARGET_DIR=/Users/alex/git/vllm-project/router/target
cargo test --features cpu,ready --lib multi_turn_tool_wait_drops_queue_cause_from_snapshot -- --nocapture --test-threads=1
```

CI builds this tree with Rust 1.95.0 (`.buildkite/test-ready.yml`, `.github/workflows/pre-commit.yml`). Rust 1.93.0 fails in unrelated code: `AtomicUsize::try_update` is still unstable there, and `src/policies/kv_aware.rs` also fails to compile. The default toolchain on this machine is 1.86.0. The command above does not change that default.

## Hardware

CPU only. This run was an Apple Silicon debug build (`rustc 1.95.0`, aarch64). No GPU, model, or vLLM worker. Do not quote these durations as prefill, decode, or KV-hit measurements.

## Success criteria

Met for this pass:

- The test exits 0.
- Full admission waits longer than binding-only for both the competing program (0.1534 s versus 0.0003 s) and agent turn 2 (0.0831 s versus 0.0003 s).
- The note separates simulated scheduler time from GPU results, and separates injected usage from observed KV.

Not met, and not attempted:

- A historical route receipt that still explains the wait after admission.
- Cross-rank migration.
- A repeated or release-profile router-overhead measurement.
- Any GPU or trace replay.

## Potential upstream contribution

A useful follow-up is a bounded, redacted decision record kept after admission: queue duration, the hold reason (in-flight turn, acting TTL, or program-count guard), and the chosen target. It should not add program ids or prompts to Prometheus labels, and it should not store request bodies.

The new unit test is a local characterization of the current snapshot. It should not land as a permanent assertion that those receipt fields stay missing. An upstream PR still needs the contributor intent gate and an independent review score of at least 80/100 in `.agents/skills/precheck-pr/SKILL.md`. This pass does not open one.
