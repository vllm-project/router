# Agent serving first pass

Local investigation of why a multi-turn agent program waits across later LLM calls. This note records one CPU scheduler probe on the checked-out commit. It does not report GPU job completion, engine queue time, or physical KV residency.

| Field | Value |
| --- | --- |
| Scheduler baseline | `305549cf2f20e78eb21eb61ee8d7f7520e256e67`. That commit does not contain this probe. The Cargo filter below matches zero tests there and exits 0. |
| Probe | Introduced in `02fd1ab` on `test/393-agent-snapshot-probe`. After the admission split, the test lives in `src/admission/diagnostics.rs`. Run the command on a revision that contains `multi_turn_tool_wait_drops_queue_cause_from_snapshot`. |
| Issues | [vllm-project/router#393](https://github.com/vllm-project/router/issues/393), roadmap item 3 in [#244](https://github.com/vllm-project/router/issues/244) |
| Test | `admission::diagnostics::tests::multi_turn_tool_wait_drops_queue_cause_from_snapshot` |

Issue 393 is open and assigned to LiangTengwen. Roadmap item 3 names `@warriorsniu`. Open PRs that touch the same area include opt-in DP admission #608 and next-turn KV prefetch #524. Merged since the RFC's `develop@57e8617` baseline: PD program scheduling #388, exact input-token facts #460, workflow return-time TTL #546, KV decision receipts #655, and the Program admission split in #743 and #773.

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

Native (non-PD) scheduling is split across `src/routers/program/` and `src/admission/`. Binding policy stays in `src/program_scheduling/`. PD scheduling is a separate path under `src/routers/http/vllm_pd_router.rs` and is outside this probe. Backend observations are HTTP scrapes of vLLM `/metrics` in `src/program_scheduling/observations.rs`. Mock workers in `tests/rust/common/mock_worker.rs` do not serve `/metrics`.

## Source references

| Concern | Location |
| --- | --- |
| Scheduler entry | `src/routers/program/mod.rs` |
| Queue and admission | `src/admission/scheduler_admission.rs` (`commit_admission` clears `queued_at` at line 1083) |
| Tool-wait TTL | `src/admission/scheduler_lifecycle.rs` |
| Cross-rank resume | `src/admission/scheduler_global.rs` |
| Live snapshot | `src/admission/diagnostics.rs` |
| Diagnostics route | `src/server.rs` `GET /scheduling/diagnostics` |
| Operator docs | `docs/program_scheduling/program-scheduling.md` |
| Metrics | `vllm_router_agent_aware_queue_wait_seconds` in `src/metrics.rs`. Labels are target ids and bounded enums, not program ids. |

## What is already implemented

On this commit the native scheduler already has program identity, rank binding, a request pool, program-count and token admission, Progress-TTL, explicit `kv_retention_ttl_seconds`, capacity-observation freshness, router-ledger fallback, exact-token facts, and shadow workflow predictions. `/scheduling/diagnostics` shows current program state, placement, `home_target`, `queued_seconds`, TTL, `shared_prefix_tokens`, `observation_fresh`, and `capacity_accounting_source`.

## Candidate gaps

These are gaps relative to RFC 393 issues 3 and 4, not a claim that the scheduler is missing.

1. The diagnostics document is a live snapshot. After `commit_admission`, `queued_seconds` becomes null. The program row no longer says how long that request waited or why the previous rank was held.
2. The snapshot has no candidate list, rejection reasons, route receipt, or critical path splitting router queue, tool wait, and worker time. The probe prints `absent_receipt_fields` for the fields missing from this snapshot. It does not fail if a later change adds them.
3. A rank rolling average, `avg_router_queue_seconds`, can still show a blend of completed requests. It is not attributed to a program, and it does not separate tool wait from queue wait.
4. This probe never receives a `/metrics` sample. Capacity accounting is `router_ledger_missing_observation` and `vllm_kv_cache_usage` is null. That is not the same as a scrape that succeeded and then stopped. After more than three polling intervals without a new sample, the source becomes `router_ledger_stale_observation`, `observation_fresh` is false, and the snapshot can still show the last `vllm_kv_cache_usage`. `shared_prefix_tokens` can still be filled from usage the caller supplies. That number is not evidence the worker still holds KV.
5. This probe uses one rank. `non_home_placement_samples` counts snapshot rows whose `placement` differs from `home_target`. It is not a migration event count: one move visible in three snapshots counts three times, and a move that returns home between snapshots counts zero. In this run the sample count was 0.

KV decision receipts from #655 are in `src/kv_decision.rs`. They record KV-aware routing decisions. They are not program-scheduling receipts, and this snapshot still has no program-level route receipt.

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

Rust 1.95.0, debug `test` profile, one run after merging current `main` (`44aecf3`) and moving the probe onto `src/admission/diagnostics.rs`. `*_queue_s` is `dispatched_at - request_arrived_at`, the same interval recorded in `avg_router_queue_seconds`. `*_acquire_s` is the wall time of the `acquire` call, including identity parsing and work after dispatch. These are scheduler delays plus the sleeps the probe inserts. They are not GPU results, and the test does not fail on these durations.

The test exited 0: 1 passed, 0 failed, 1972 filtered out, finished in 0.33s.

```text
agent-serving-probe mode=binding_only agent_span_s=0.0082 competitor_queue_s=0.0001 competitor_acquire_s=0.0002 turn2_queue_s=0.0003 turn2_acquire_s=0.0003 decision_s=0.0061 injected_tool_ttl_s=0.12 injected_past_ttl_s=0.150 injected_worker_hold_s=0.080 shared_prefix_tokens=40 kv_cache_usage=none observation_fresh=false accounting=router_ledger_missing_observation non_home_placement_samples=0 absent_receipt_fields=candidates,rejection_reasons,route_receipt,critical_path,tool_wait_seconds,migration_count queued_seconds_during_tool_wait=None queued_seconds_after_admit=Some(None) avg_router_queue_s=0.0008
agent-serving-probe mode=program_admission agent_span_s=0.2373 competitor_queue_s=0.1539 competitor_acquire_s=0.1539 turn2_queue_s=0.0827 turn2_acquire_s=0.0828 decision_s=0.0006 injected_tool_ttl_s=0.12 injected_past_ttl_s=0.150 injected_worker_hold_s=0.080 shared_prefix_tokens=40 kv_cache_usage=none observation_fresh=false accounting=router_ledger_missing_observation non_home_placement_samples=0 absent_receipt_fields=candidates,rejection_reasons,route_receipt,critical_path,tool_wait_seconds,migration_count queued_seconds_during_tool_wait=Some(Some(0.000148167)) queued_seconds_after_admit=Some(None) avg_router_queue_s=0.0790
```

| Quantity | Binding-only | Full admission | How to read it |
| --- | --- | --- | --- |
| Competitor queue (`dispatched_at - request_arrived_at`) | 0.0001 s | 0.1539 s | Printed only. Full admission holds the only slot for the 0.12 s acting TTL, then the 150 ms sleep and `tick()` release it. |
| Competitor acquire wall time | 0.0002 s | 0.1539 s | The whole `acquire` call. Close to the queue interval on this run. |
| Agent turn 2 queue | 0.0003 s | 0.0827 s | Printed only. Full admission waits through the injected 80 ms hold of the other program. |
| Agent turn 2 acquire wall time | 0.0003 s | 0.0828 s | The whole `acquire` call. |
| Agent span until turn 2 dispatch | 0.0082 s | 0.2373 s | Not comparable as job completion time. The binding-only path never sleeps for the TTL. |
| Non-blocked acquire and complete | 0.0061 s | 0.0006 s | One debug sample. Binding-only ran first. This is not a router-overhead result. |
| `queued_seconds` while the second program is waiting, sampled immediately after turn 1 completes | absent | 0.00015 s | The live sample is the age at that instant, not the 0.1539 s the acquire later spent. |
| `queued_seconds` after that program is admitted | null | null | The wait is gone from the program row. |
| Rank `avg_router_queue_seconds` after both programs complete | 0.0008 s | 0.0790 s | Unlabeled average of completed requests. The admission figure matches a blend of the near-zero first turn, the 0.1539 s competitor wait, and the 0.0827 s second turn. |
| `non_home_placement_samples` | 0 | 0 | Sampled rows, not migration events. One rank. Placement stayed on `rank-0`. |
| `shared_prefix_tokens` | 40 | 40 | Usage passed into `complete`. |
| `vllm_kv_cache_usage` | null | null | No engine observation has ever arrived. |
| `observation_fresh` | false | false | Missing scrape. A later scrape outage would be `router_ledger_stale_observation` and could still show the last KV usage. |
| Capacity source | `router_ledger_missing_observation` | same | Router ledger fallback because this probe never scraped `/metrics`. |

The acting-TTL assumption held: after turn 1 completed, the agent stayed `active` / `acting` with TTL remaining set, and the second program stayed queued until the TTL elapsed. After turn 2 was dispatched and before it completed, its row was `reasoning` and `queued_seconds` was null.

## Test command

Run this from the repository root on a revision that contains the probe. `agent-serving-checkpoint.md` is a local recovery note, not these reproduction steps.

```bash
cargo test --features cpu,ready --lib multi_turn_tool_wait_drops_queue_cause_from_snapshot -- --nocapture --test-threads=1
```

CI builds this tree with Rust 1.95.0 (`.buildkite/test-ready.yml`, `.github/workflows/pre-commit.yml`).

## Hardware

CPU only. This run was an Apple Silicon debug build (`rustc 1.95.0`, aarch64). No GPU, model, or vLLM worker. Do not quote these durations as prefill, decode, or KV-hit measurements.

## Success criteria

Met for this pass:

- The test exits 0.
- Pass/fail checks are scheduler state. Binding-only does not queue the second program during the in-flight turn. Full admission queues it, clears `queued_seconds` when that program is admitted, and shows agent turn 2 as `reasoning` with `queued_seconds` null after dispatch and before completion.
- Printed `competitor_queue_s` and `turn2_queue_s` are `dispatched_at - request_arrived_at`. They are probe output, not CI time limits. `competitor_acquire_s` and `turn2_acquire_s` are the surrounding call duration.
- The note separates simulated scheduler time from GPU results, and separates injected usage from observed KV. The missing-scrape result is not described as a stale scrape.

Not met, and not attempted:

- A historical route receipt that still explains the wait after admission.
- Cross-rank migration.
- A repeated or release-profile router-overhead measurement.
- Any GPU or trace replay.

## Potential upstream contribution

A useful follow-up is a bounded, redacted decision record kept after admission: queue duration, the hold reason (in-flight turn, acting TTL, or program-count guard), and the chosen target. It should not add program ids or prompts to Prometheus labels, and it should not store request bodies.

The new unit test is a local characterization of the current snapshot. It should not land as a permanent assertion that those receipt fields stay missing. An upstream PR still needs the contributor intent gate and an independent review score of at least 80/100 in `.agents/skills/precheck-pr/SKILL.md`. This pass does not open one.
