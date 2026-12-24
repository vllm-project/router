# Checkpoint: agent-serving first pass

Status: local recovery note only. Reproduce the probe from [agent-serving-first-pass.md](agent-serving-first-pass.md). The notes below record the interrupted first attempt and are not the upstream reproduction steps.

| Field | Value |
| --- | --- |
| Recovered from | Cursor request `bf81f4af-10f4-46ef-9dc8-6a3afb9fb890` |
| Failure | `database or disk is full` while Rust 1.93 was compiling the probe |
| Repo | `vllm-project/router` |
| Branch | `main` tracking `origin/main` |
| Commit | `305549cf2f20e78eb21eb61ee8d7f7520e256e67` (`perf(kv-index): spend tokio coop budget instead of yielding per live frame`, 2026-12-11) |
| Uncommitted work | `src/admission/diagnostics.rs` only. The probe started in `src/program_scheduling/diagnostics.rs` before the admission split. |
| Not written | `docs/investigations/agent-serving-first-pass.md` |
| Not done | test run, `rustfmt`, commit, upstream PR |

Disk at checkpoint time: `/System/Volumes/Data` reported 100% used with about 2.3 GiB available. `router/target` was only 2.3 MiB, so the library build did not finish. Default `rustc` is 1.86.0; this tree needs 1.93.0 (`asynk-strim` requires 1.89). Do not rerun Cargo until there is free space.

## What the crashed request already established

Issue [#393](https://github.com/vllm-project/router/issues/393) is an open RFC assigned to LiangTengwen. Roadmap item 3 in [#244](https://github.com/vllm-project/router/issues/244) is the same topic and is marked for `@warriorsniu`. Open does not mean unclaimed.

On this commit, program scheduling is already a large opt-in path, not a stub:

- Native scheduler: `src/routers/program/`, `src/admission/` (`scheduler.rs`, `scheduler_admission.rs`, `scheduler_lifecycle.rs`, `scheduler_global.rs`, `diagnostics.rs`), and `src/program_scheduling/observations.rs`.
- Docs: `docs/program_scheduling/`.
- HTTP hook and `/scheduling/diagnostics`: `src/routers/http/router.rs`, `src/server.rs`.
- Merged since the RFC baseline (`develop@57e8617`): PD program scheduling #388, exact input-token facts #460, workflow return-time TTL #546.
- Still open and not in this tree: KV decision receipts #655 (`src/kv_decision.rs` is absent), DP admission #608, next-turn KV prefetch #524, program-scheduling perf test #413.

RFC issue 3 still matches the code. `/scheduling/diagnostics` is a live snapshot. It has `queued_seconds`, placement, `home_target`, `observation_fresh`, `capacity_accounting_source`, and `shared_prefix_tokens`. It does not keep candidate lists, rejection reasons, a route receipt, or a critical path that splits router queue, tool wait, and worker time. `commit_admission` clears `queued_at`, so queue time disappears from the program row after dispatch. Rank rolling `avg_router_queue_seconds` can retain an unlabeled average after completion. Backend KV usage stays null when no `/metrics` scrape exists; mock workers in `tests/rust/common/mock_worker.rs` do not serve `/metrics`.

## Selected experiment, not yet run

CPU-only, in-process `ProgramScheduler`. No GPU, no HTTP mock worker, no new metrics.

Test: `multi_turn_tool_wait_drops_queue_cause_from_snapshot` in `src/admission/diagnostics.rs`.

One rank, `max_active_programs_per_target = 1`. Compare `binding_only: true` with full admission.

1. Agent turn 1 acquires and stays in flight.
2. A second program arrives. Binding-only should admit it immediately. Full admission should queue it.
3. Turn 1 completes with `kv_retention_ttl_seconds = 0.12` and `cached_prompt_tokens = 40`, which is usage injected by the test, not an engine KV event.
4. After 150 ms the probe calls `tick()`. The queued program should then be admitted, and its `queued_seconds` should be gone.
5. Agent turn 2 arrives while the other program is still in flight, then waits through an injected 80 ms hold.

The test prints one `agent-serving-probe` line per mode. Those lines are the only measurements that may be copied into the investigation note. Until the test passes, every timing claim is unverified.

Assumptions the run has to confirm:

- A non-zero request TTL leaves the program `active` / `acting` and continues to block the only slot.
- `shared_prefix_tokens` becomes 40 from the injected usage.
- `observation_fresh` stays false and `capacity_accounting_source` is `router_ledger_missing_observation`.
- Placement never leaves `rank-0` (migration count 0). This probe does not exercise cross-rank migration.

## Resume plan

1. Free disk space. Leave this Cargo build stopped until the data volume is no longer at 100%.
2. Format and compile only this test, with the toolchain override and without changing the default toolchain:

```bash
cd /Users/alex/git/vllm-project/router
RUSTUP_TOOLCHAIN=1.95.0 cargo fmt -- src/admission/diagnostics.rs
RUSTUP_TOOLCHAIN=1.95.0 cargo test --features cpu,ready --lib multi_turn_tool_wait_drops_queue_cause_from_snapshot -- --nocapture --test-threads=1
```

3. If an assertion fails, record the actual scheduler behavior and tighten the probe to that behavior. Do not invent timings.
4. Write `docs/investigations/agent-serving-first-pass.md` from the architecture notes above plus the real `agent-serving-probe` lines. Label every duration as simulated scheduler time. State that KV reuse here is test-supplied usage, not GPU residency.
5. Keep the change local. An upstream PR still needs the contributor intent gate and an independent review score of at least 80/100 in `.agents/skills/precheck-pr/SKILL.md`. This characterization test documents a missing receipt; it should not land as a permanent assertion that receipts stay absent.

Success for the resumed pass: the test exits 0, the note quotes the printed probe lines, and binding-only queue time is visibly below full admission for both the competitor and agent turn 2. Hardware for this pass: CPU only, Rust 1.93. GPU results are out of scope.
