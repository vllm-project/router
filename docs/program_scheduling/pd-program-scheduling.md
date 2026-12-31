# PD Program Scheduling

Program-scoped scheduling for prefill/decode (PD) disaggregated serving. A *Program* is one logical agent task: a sequence of model requests separated by tool calls. Instead of routing each turn independently, the Router keeps a Program identity, prefers a stable decode (D) rank across turns, admits Program work against D capacity and fairness limits, and bounds prefill (P) concurrency.

Warm remote KV reuse extends this: a returning turn may **read** the KV that the previous turn left on the same D source instead of recomputing the prefix on P, and the Program may **keep its logical seat** across tool gaps through an automatic TTL. Any unreadable/expired/mismatched source falls back to a cold P→D handoff.

Design: [RFC #376](https://github.com/vllm-project/router/issues/376). Implemented by [#388](https://github.com/vllm-project/router/pull/388) (Program-scoped cold routing) and [#461](https://github.com/vllm-project/router/pull/461) (warm remote reuse and automatic TTL).

## What the feature does

| Capability | Behavior | Default |
| --- | --- | --- |
| Program-scoped cold routing | Program identity, D-rank affinity, capacity-checked admission, bounded P prefill permits. Each turn is a cold P→D handoff. | inactive unless `program_scheduling` is configured with `--vllm-pd-disaggregation` |
| Warm remote KV reuse | A returning turn may read retained KV from the same D source (`WarmRemote`); every mismatch, expiry or read failure falls back to cold. | off (`pd.warm_remote=false`) |
| Automatic Acting TTL | The Program keeps its logical seat across tool gaps; the TTL is fitted online or from a calibration table. | off (`pd.automatic_ttl=false`) |

A `program_scheduling` block opts HTTP and static gRPC P/D workers into Program scheduling. Without a Program identity, requests follow the native Router policy and the native request-level PD path. A turn that Program scheduling takes is never held by `--session-affinity`. Every other request follows the stage policy, with the session pin in front when the pin is on and the request has a session id.

Static gRPC Program placement checks the model and aliases reported by both workers.
The reported model is stored for Program placement. Native requests use the existing worker registry model.

What this feature does **not** claim:

- no physical KV reservation on D — a logical seat is not a KV guarantee;
- no cross-turn compute reuse beyond the verified prompt prefix;
- no guarantee that Program completion time improves on every workload.

## Prerequisites

1. **P/D mode.** The examples start the Router with `--vllm-pd-disaggregation`, at least one `--prefill` target and at least one `--decode` target, and `--kv-connector nixl`.
2. **Matching vLLM build.** The HTTP warm path speaks `vllm-0.28.0-pd-feedback-v1`: the engine must expose `GET /pd_capabilities` and return `kv_transfer_params` / `pd_feedback` for completed requests. `pd.protocol_revision` must match that revision.
3. **Per-DP-rank token capacity.** `token_capacity_per_dp_rank` must equal the KV token capacity of one decode rank (for example `--kv-cache-memory-bytes / bytes_per_token`).
4. **Program identity in requests** (see [Program identity](#program-identity)).
5. **Warm remote only:** decode engines must export reusable source blocks:
   `--kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_both", ... "kv_connector_extra_config":{"backends":["UCX"],"bidirectional_kv_xfer":true,"decoder_kv_blocks_ttl":600}}'`.
   Without `bidirectional_kv_xfer` the Router keeps the cold path and reports `missing_candidate_metadata`.

## Quick start

The command below sets only values without a usable default: `token_capacity_per_dp_rank` is required, and `enable_batch_gain_admission` defaults to `true` but is rejected in PD mode. Every other knob has a default listed in the configuration reference.

```bash
vllm-router \
  --host 0.0.0.0 --port 8000 \
  --vllm-pd-disaggregation \
  --prefill http://p0:8001 --decode http://d0:8002 --decode http://d1:8003 \
  --kv-connector nixl --policy round_robin \
  --enable-program-scheduling \
  --program-scheduling-config-json '{
    "token_capacity_per_dp_rank": 873808,
    "enable_batch_gain_admission": false
  }'
```

To enable warm remote KV reuse and the automatic TTL, add to the same JSON:

```json
"pd": {
  "warm_remote": true,
  "automatic_ttl": true,
  "ttl_online": true
}
```

Set `decoder_kv_blocks_ttl` above the p95 tool gap so the D source can still serve the retained blocks when the next turn arrives.

Register each P/D rank once. An unpinned endpoint and a pinned URL for
the same rank cannot share separate Program concurrency limits.

## Static gRPC P/D

Use static `grpc://` URLs and NIXL pull for every Prefill and Decode worker.
A remote Program turn waits for Prefill and requires a valid pull handoff
before dispatching Decode. Native requests keep the existing connector behavior.
The Router checks that workers accept token IDs and use vLLM 0.30.0 or later
for KV transfer.
The same checks apply when adding workers at runtime. The Router records
the served model name and aliases from the Control service on each rank.
Both P and D must serve the requested model. If `model` is omitted, they must
share a served name or alias. The Router filters P before rendering or execution.
For a chat request, the frontend prepares the input once. A completion must
carry a single flat token-ID array. KV pricing, the P and D calls and the
admission count all use the same post-truncation IDs. P and D share an engine
`request_id`. Each turn gets a fresh ID even when D stays fixed. The connector
determines whether a separate `transfer_id` is needed.

Map every D base URL to the corresponding HTTP metrics base. The P pressure
guard also needs a mapping for each P unless `pd.prefill_kv_high_watermark`
is zero. Omit `@rank` and `/metrics` in these mappings. The following
configuration enables capacity-first KV placement. Set both worker policies to
`kv_aware` (for example with `--policy kv_aware`). Queued work reservations are optional.

```json
{
  "capacity_first_binding": true,
  "binding_strategy": "kv_aware",
  "token_capacity_per_dp_rank": 32768,
  "enable_batch_gain_admission": false,
  "metrics_base_urls": {
    "grpc://p0:50051": "http://p0:8000",
    "grpc://d0:50052": "http://d0:8000"
  }
}
```

Admission supplies the eligible ranks. The policy compares
Program reservations plus the uncached prompt. If any price is missing,
all ranks use the larger of the Program count and the worker's in-flight
request count. Tied Decode ranks rotate within the model pool on successful multi-rank bindings. The Router
selects Prefill independently on each turn. A hybrid layout also requires static NIXL workers,
a KV-aware Prefill policy and an explicit `--pd-pair` allowlist covering
every P. The allowlist applies to first placement and subsequent turns.

Service discovery, warm remote reads, LocalAppend and warm automatic TTL
require HTTP P/D workers. The Router rejects incompatible configurations.
KV-aware Program binding, queued Prefill reservations, recompute weighting
and Decode request limits require static gRPC P/D pools. HTTP Program requests use the existing selection and admission path.
The gRPC Program path requires the KV settings above and supports cold Progress-TTL.

Static gRPC P/D with Program scheduling cannot be combined with `--epd-config`.
This path does not run the encoder stage, so startup refuses the combination.
HTTP P/D and gRPC E+PD can be combined. See [EPD routing](../epd.md#program-scheduling).

### Queue accounting and local prefill

With static gRPC P/D worker URLs, set `pd.reserve_prefill_work` to include assigned
work waiting for D or P permits. vLLM service discovery requires this option
to be disabled. Before gRPC dispatch, the Router rechecks the selected P's
KV index using the prepared token IDs and charges the updated estimate.
Worker progress messages then correct the remaining work. When using KV-aware P
routing on static workers, `pd.prefill_recompute_weight` scales the estimated
uncached tokens for ranking even when queue reservations are disabled.
The active ledger tracks unweighted work.

Each Prefill rank grants execution permits in FIFO order. A cancelled gRPC
Prefill keeps its permit until abort cleanup finishes. Cancelling sequential
Prefill immediately releases the unused Decode permit. Once Decode starts,
the Program holds its Decode permit through stream cancellation and the
bounded gRPC Abort attempts, including a D-local prefill. Set
`pd.max_decode_requests_per_target` to cap execution requests on each D
rank before they reach P. Set `pd.decode_priority_max_wait_seconds` to enable
Decode cost ordering. Age starts when a request queues for a Decode permit.
Once an eligible request reaches that age, the gate
gives precedence to the oldest eligible request. Decode and Prefill waits
share the deadline measured from the request's original arrival, including
any guarded retry. `pd.progress_ttl` separately enables the existing
Progress-TTL fit for cold Program turns.

For guarded local prefill, set `pd.guarded_local_prefill` and choose a
[`--pd-bypass-policy`](../load_balancing/kv_aware.md#prefill-bypass).
Use static NIXL pull workers with KV-aware Decode and a Decode worker build
that advertises `nixl_pull_local_prefill` for its live KV layout. Decode must
report its KV publishers through gRPC discovery. A manual Decode
`pd_kv_event_sources` override is rejected when guarded local prefill is enabled.
Chat histories with tool or function calls use remote Prefill.
After normal Program admission, the Router checks its P/D ledger for other
pending or active requests on the selected D rank. Worker running and waiting
counts can lag behind this ledger. The Router rechecks occupancy, the publisher,
the cache layout, and the verified prefix when it reserves D. The local token
budget includes any replay window that D must recompute, even when NIXL could
reuse those pages during a remote transfer. The worker enforces
`max_local_prefill_tokens` against its own cache lookup. A marked budget
refusal before the worker sends any response frame, including prompt info or
progress, can trigger one P→D retry on the bound D rank using the original
queue deadline.

## Program identity

The default `program_scheduling_enable_key` requires `vllm_xargs.agentic_context` in the request body:

```json
{
  "model": "pd-model",
  "prompt": [1, 2, 3, 4],
  "vllm_xargs": {
    "agentic_context": {
      "program_id": "session-42:lead",
      "task_id": "session-42",
      "session_id": "session-42",
      "agent_id": "lead",
      "agent_role": "lead",
      "parent_program_id": null,
      "priority": 0,
      "deadline_seconds": 30.0,
      "expected_output_tokens": 512,
      "kv_retention_ttl_seconds": 20.0
    }
  }
}
```

Rules enforced by the Router:

- `program_id` is the Program key. If omitted, it is derived from `task_id` + `agent_id` (default `lead`). Identical Program IDs under different served models stay separate.
- `parent_program_id` / `root_program_id` / `agent_role` / `blocks_parent` / `step_id` are optional lineage fields used for admission ordering.
- Hints (`priority`, `deadline(_seconds)`, `expected_output_length`/`expected_output_tokens`, `kv_retention_ttl(_seconds)`) live for exactly one request. The retention TTL is honored only with `pd.explicit_ttl=true`.
- Subagents should set `blocks_parent=true` when the parent must not proceed before the child finishes.
- `program_scheduling_enable_key: "auto"` additionally accepts `agent_hint` and supported framework session/agent headers; keep the canonical key in production so identity comes from one place.

## Engine and client contract for warm remote reuse

- `/v1/completions` requests must use token-id prompts with `return_token_ids: true`, `n=1`, `best_of=1`.
- Streaming requests must also set `stream_options.include_usage=true`: the completed turn is fenced against the reported completion-token count, so without the final usage chunk no candidate is published (counted as `missing_usage`).
- Chat-completion requests keep the cold Program path.

## How a turn is scheduled

1. Resolve the Program identity. A request without one follows native routing.
2. Admit the FIFO head on a compatible D rank. Check the logical count,
   token budget and fresh backend observations. A serial successor can run
   after the previous attempt settles.
3. Select P for the turn. Remote work waits for a P permit and
   releases it after the P body ends. A local D-only attempt skips the
   P permit. After a guarded local refusal, gRPC selects P again. Once both
   permits are held, gRPC rechecks the selected P's KV cache to account for
   work saved during the wait. If that P is already unavailable, a turn on
   the warm protocol returns HTTP 503 instead of joining the permit queue.
   A turn declined to the cold path still waits.
4. Hand off P→D. A completed D response can publish a verified warm prefix
   with a single-use lease. A successor checks the source epoch again before
   reuse. TTL retention keeps a Program seat independently of execution permits.

The original registration time sets a single deadline across admission,
P queues, local preparation and pre-output retries. This also applies
to FIFO deployments that previously received a separate P wait budget.
An expired deadline returns HTTP 429 before dispatching a new attempt.
An attempt already in flight can complete its P→D handoff and response
delivery under the transport timeouts.

The worker's internal processed-request counter advances once per attached
stage for user traffic, including Program-bound Decode. A `/health_generate`
probe holds Prefill capacity, skips that counter, and skips the KV-aware Prefill
admission metrics `vllm_router_pd_prefill_decisions_total`,
`vllm_router_pd_new_prefill_tokens` and `vllm_router_pd_credited_prefix_tokens_total`,
and the policy routing decision counter
`vllm_router_prefix_routing_decisions_total`.

For cold HTTP P/D requests, the Router preserves the upstream HTTP status
and returns a [normalized JSON error](../pd_error_handling.md). A 429 can
include `Retry-After`. Warm reads from a reused source follow a separate path.
A warm read failure (5xx or transport error) or a local append failure before
generated output can start one cold attempt if time and capacity allow.
No path retries after publishing output. Dropping the response releases the
attempt. Local guard failures, such as a stream ending before any output,
remain Router 503s.

## Configuration reference

### Core Program scheduling

| Field | Default | Notes |
| --- | --- | --- |
| `token_capacity_per_dp_rank` | required in PD | KV tokens of one D rank; capacity and low-watermark checks use it |
| `max_active_programs_per_target` | `0` (auto) | auto = `2 × pd.max_prefill_requests_per_target`, clamped to `[4, 64]`; set explicitly to reproduce a run |
| `admission_waiting_request_threshold` | `0` (auto) | auto = `2 × pd.max_prefill_requests_per_target`, clamped to `[4, 64]`; `1` makes the active-Program bound ineffective |
| `capacity_first_binding` | `false` | Enable only with `kv_aware` binding to rank targets that can admit the front turn. Incompatible with `binding_only`. |
| `binding_strategy` | `consistent_hash` | `consistent_hash`, `program_round_robin`, `least_program_count`, `reasoning_token_balance`, `cache_aware`, `kv_aware` (requires `capacity_first_binding`) |
| `global_queue` | `false` | one Router-wide Program queue instead of per-rank queues |
| `resume_order` | `mru` | `mru` or `fcfs` |
| `queue_timeout_seconds` | `600` | one absolute queue deadline from registration through admission and P permit acquisition (including a retry). Expiry returns HTTP 429. Work already executing and response streaming keep their own timeouts |
| `force_resume_timeout_seconds` | `300` | relaxes growth reserve for a starved Program; capacity/count gates still apply |
| `paused_retention_ttl_seconds` | `1800` | how long a paused Program keeps its record |
| `decode_buffer_tokens` | `100` | per-request output reserve added to context accounting |
| `max_acting_ttl_seconds` | `10` | upper bound for the Acting TTL; raise it when tool gaps are long |
| `high_watermark_ratio` / `low_watermark_ratio` | `1.0` / `1.0` | admission watermarks on the accounted capacity |
| `max_segment_rounds` | `14` | maximum serving segment before yielding for fairness |
| `stats_window_size` | `100` | rolling observation window |
| `metrics_interval_seconds` | `1.0` | backend observation cadence (also stale-metric threshold) |
| `enable_batch_gain_admission` | `true` (must be `false` in PD) | uncalibrated batch-gain credit is rejected in PD mode |

### `pd` — PD routing and admission

| Field | Default | Notes |
| --- | --- | --- |
| `max_prefill_requests_per_target` | `1` | P concurrency permits per prefill target. Decode-only multi-prompt `/v1/completions` skips this gate |
| `max_decode_requests_per_target` | `0` | Maximum dispatched Program requests per D rank. Zero disables this gate. |
| `decode_priority_max_wait_seconds` | `0` | Age at which waiting requests take FIFO precedence. Zero makes the gate FIFO. |
| `decode_priority_chunk_tokens` | `0` | Optional Prefill chunk size for estimating request cost. |
| `progress_ttl` | `false` | Fit the existing Progress-TTL for cold P/D turns. |
| `guarded_local_prefill` | `false` | Allow guarded D-local prefill in static NIXL pull gRPC P/D. |
| `reserve_prefill_work` | `false` | Static P/D only. Atomically choose P and reserve its queued work. Only Program placement sees the queued work. With KV-aware routing at zero temperature and warm remote disabled, equal work and request counts are resolved by hashing the Program key with each endpoint. |
| `prefill_recompute_weight` | `1` | Positive integer multiplying new tokens when ranking KV-aware P candidates. Accounting uses unweighted work. |
| `explicit_ttl` | `false` | honor request-supplied `kv_retention_ttl` (bounded by `max_acting_ttl_seconds`) |
| `exclusive_capacity_accounting` | `true` | treat native D occupancy and Program reservations as the same KV instead of adding them |
| `prefill_kv_high_watermark` | `0.85` | when P KV usage is above it, tighten the Program-count cap back to the P permit count; `0` disables |
| `prefill_kv_window_seconds` | `10.0` | sampling window for the P watermark guard |
| `kv_events` | `false` | subscribe to KV events for advisory residency; never authorizes a transfer |
| `kv_hash_mode` | `sha256` | `sha256`, `python_hash_seed`, `xxhash_cbor` |

For example, set `"pd": {"reserve_prefill_work": true, "prefill_recompute_weight": 8}` in the Program scheduling JSON to count work while waiting for a P permit. With `kv_aware`, the score is outstanding tokens plus the weighted estimate of new tokens. If any eligible P has unknown work, all candidates use request counts for that decision. Native policies see only dispatched work. Cancelling rolls back the pending charge. Dispatch transfers it to the active ledger in the same operation. Set `reserve_prefill_work` to `false` or omit it to restore in-flight-only accounting.

### `pd` — warm remote KV reuse

| Field | Default | Notes |
| --- | --- | --- |
| `warm_remote` | `false` | enable D→P warm reads |
| `protocol_revision` | `vllm-0.28.0-pd-feedback-v1` | must match the engine overlay |
| `warm_min_p_kv_usage` | `0.0` | only route warm when the target P's scraped KV usage is at least this value (`0` = always) |
| `warm_max_p_running` | unlimited | only route warm when the target P's scraped running requests are at most this value |
| `max_prefix_tokens` | `32768` | largest verified prefix that may be published or pulled |
| `max_candidate_tokens` | `2097152` | total retained prefix tokens across candidates |
| `max_candidates` | `4096` | candidate-count bound |
| `max_metadata_bytes` | `262144` | bound on engine metadata inspected per message |
| `max_response_bytes` | `8388608` | bound on a buffered non-streaming response body; the response tracker uses the same bound so a large completion still publishes a candidate |
| `lease_margin_seconds` | `1.0` | safety margin before the source lease expires |
| `capability_cache_seconds` | `15.0` | Router-side `/pd_capabilities` cache; `0` disables; re-probed when the worker registry changes or an epoch mismatches |
| `local_append` | `false` | local decode reuse; requires a versioned calibration |

### `pd` — automatic TTL

| Field | Default | Notes |
| --- | --- | --- |
| `automatic_ttl` | `false` | enable the automatic Acting TTL |
| `ttl_online` | `false` | fit the TTL from online rank statistics when no calibration table exists; sub-knob, requires `warm_remote`, `local_append` or `automatic_ttl` |
| `ttl_gamma` | `1.0` | wait-cost weight in the TTL solver |
| `ttl_min_samples` | `16` | interval samples required before the solver may return a positive TTL |
| `ttl_min_gain_seconds` | `0.001` | minimum utility for a positive TTL |
| `feedback` | `false` | use measured residency probability in TTL keep/drop; sub-knob, requires `warm_remote`, `local_append` or `automatic_ttl` |
| `calibration` | none | offline-calibrated PD cost table |

Configuration is strict: unknown fields inside `program_scheduling`/`pd` are rejected, and numeric bounds are validated at startup. `feedback` and `ttl_online` are sub-knobs: configuring them without `warm_remote`, `local_append` or `automatic_ttl` is rejected instead of silently enabling the warm executor.

`warm_min_p_kv_usage` and `warm_max_p_running` read the per-P metrics scrape (`/metrics` of each prefill endpoint, sampled every `pd.prefill_kv_window_seconds`, values fresh for three windows). The scrape runs whenever warm reads are enabled, even if `pd.prefill_kv_high_watermark` is `0`. When a sample is missing or stale the gate stays open (warm is not suppressed) and `warm_skipped_pressure` only counts samples that actually blocked a warm read.

## Observability

`GET /get_loads` returns the live Program state under `program_scheduling`:

- `scheduler.ranks[]`: `target_id`, `dp_rank`, `configured_token_capacity`, `router_estimated_used_tokens`, `router_active_programs`, `router_queued_programs`, `vllm_running_requests`, `vllm_waiting_requests`, `observation_age_seconds`, `observation_fresh`, `capacity_accounting_source`, rolling averages (`avg_e2e_seconds`, `avg_router_queue_seconds`, `avg_context_growth_tokens`, …), and the per-rank Program list with `state`/`status`;
- `scheduler.prefill_cache_hit_rate` / `prefill_cache_healthy`: P-side prefix-cache signals used by the admission policy;
- `warm_remote`: present when warm remote reuse is configured; it contains `warm_enabled`, `automatic_ttl`, `candidate_count`, `counters`, `feedback`.

Counters worth watching first:

| Counter | Meaning |
| --- | --- |
| `candidate_published` / `candidate_claimed` | a completed turn published a reusable candidate / a successor claimed it |
| `warm_external_read` / `warm_local_cache_hit` | warm route actually pulled KV from D / was satisfied by P cache |
| `candidate_rejected_*` | why a claim was refused (`prefix`, `identity`, `expiry`, `attempt`, `placement`) |
| `capability_cold_fallback`, `source_epoch_rejected` | capability probe failed or the source changed; the request stayed cold |
| `request_shape_unsupported` | request did not meet the exact-token contract (text prompt, missing `return_token_ids`, `n>1`, over-budget context) |
| `missing_usage` | a completed turn had no usage report (streaming without `stream_options.include_usage`), so no candidate was published |
| `missing_candidate_metadata` | engine did not export source metadata (`bidirectional_kv_xfer` off?) |
| `automatic_ttl_positive` / `_zero` / `automatic_ttl_online` | TTL decisions |
| `expired_before_read`, `warm_read_cold_retry` | lease expired between claim and read / one bounded cold retry after a failed read |
| `capability_cache_hit` | Router reused a cached engine identity |

With `pd.warm_remote` enabled, the Router exposes `vllm_router_warm_remote_total{result}` on its Prometheus endpoint. Use `sum by (result) (rate(vllm_router_warm_remote_total[5m]))` to track the event rates.

| Result | What increments the counter |
| --- | --- |
| `hit` | The prefill worker reports reading tokens from remote KV. |
| `miss` | A candidate is missing, rejected or skipped, a warm read falls back to a cold retry, or the worker reports no remote tokens. |
| `invalidated` | A source change or loss of KV events removes one or more unexpired candidates. Expired entries do not count, even before the next cleanup. |

A claimed candidate contributes one miss if the router selects local append, even if the local attempt later needs a cold retry. In `/get_loads`, `warm_skipped_local` takes precedence over a provisional cold choice. Otherwise, `warm_skipped_pressure`, `warm_skipped_capability` or `calibrated_cold_preferred` identifies the reason for skipping the warm read.

If the worker omits `pd_feedback`, the router records no read result. If the field is present, only a positive integer in `external_cached_tokens` counts as a hit. Null feedback and missing or invalid counts are misses.

Router Prometheus metrics expose the native `vllm_router_processed_requests_total` split per worker, which is the quickest way to confirm Program affinity: native round-robin stays near-even, while Program scheduling skews by Program count.

## When to use it

Enable Program-scoped PD routing when agent traffic is multi-turn, several Programs share the deployment, and you want Program-level fairness and stable D placement instead of per-request round-robin.

Enable warm remote reuse when **P recomputation of shared prefixes is a meaningful part of turn latency**. Two conditions make the warm path valuable:

1. the deployment lets D retain and export blocks (`bidirectional_kv_xfer=true`, a `decoder_kv_blocks_ttl` longer than the typical tool gap), and
2. P's own prefix cache misses often (saturated P, working set larger than the cache, or restarted prefill workers).

If P already hits its own prefix cache, warm reads add little: the Router still selects the warm route, but the engine reports `warm_local_cache_hit` and no extra KV moves.

Do **not** enable the automatic TTL when the interactive tail matters more than average Program completion: keeping seats across gaps can make later Programs wait. Start with `automatic_ttl=false`, then enable it with a bounded `max_acting_ttl_seconds` after checking `automatic_ttl_positive`, admission queue wait, and request p99.

## Tuning recipes

**Small deployment, few Programs.** Keep `max_active_programs_per_target` at or above the expected concurrent Program count; otherwise admission just adds queueing. Raise `admission_waiting_request_threshold` only if backend D queues are long.

**Saturated P, long shared prefixes.** Raise `max_prefix_tokens` above your longest prompt, keep `max_candidate_tokens` at roughly `max_prefix_tokens × expected concurrent Programs`, set `decoder_kv_blocks_ttl` above the p95 tool gap, and leave `warm_min_p_kv_usage` at `0` so warm reads are always considered. Expect the `warm_external_read` share to track P's miss rate.

**Tool gaps are long (tens of seconds to minutes).** Warm reuse only helps if the source lease outlives the gap. Increase `decoder_kv_blocks_ttl`, then `max_acting_ttl_seconds`; automatic TTL stays zero until its interval window matures. A TTL beyond the source lease only skips re-admission, not recomputation.

**Admission is thrashing.** Check `scheduler.retained_requests` and `queue_timeout_seconds`. With capacity-first binding, new Programs waiting for a rank count toward this total even when every rank reports zero `router_queued_programs`. Check worker availability and metrics freshness before adjusting the active Program limit or TTL.

## Troubleshooting

| Symptom | Likely cause | Action |
| --- | --- | --- |
| Requests take the native path | no Program identity, or `enable_key` set to `vllm_xargs.agentic_context` without `vllm_xargs.agentic_context` | check the request body and the Router startup config |
| Startup rejected | `token_capacity_per_dp_rank` missing, `binding_only`, `enable_batch_gain_admission`, or unknown `pd.*` fields | fix the config JSON (validation is strict) |
| `request_shape_unsupported` grows | text prompt, missing `return_token_ids`, `n>1`, or prompt longer than `max_prefix_tokens` | use token-id `/v1/completions` with `return_token_ids=true`, raise the bound |
| `missing_usage` grows | streaming without `stream_options.include_usage` | add the final usage chunk request |
| `missing_candidate_metadata` grows | decode engine does not export source blocks | set `bidirectional_kv_xfer=true` (and a `decoder_kv_blocks_ttl`) |
| `warm_local_cache_hit` dominates, no benefit | P cache already covers the prefix | expected; warm reuse has little to save in this regime |
| `capability_cold_fallback` / 503s | engine capability probe timing out under load | keep `capability_cache_seconds > 0` (default 15 s); the cache is fenced by registry revision and epoch |
| `candidate_rejected_prefix` grows | successor prompt does not start with the previous prompt | check that the framework sends the conversation prefix unchanged; rewrites/new branches are rejected by design |
| 429 queue timeouts | Admission, preparation or P waiting consumed the shared budget | Locate the slow stage before tuning its capacity, retention TTL or the total queue budget |
| Request p99 regresses | seat retention or affinity queueing | lower `max_acting_ttl_seconds`, disable `automatic_ttl`, or reduce affinity pressure |
| Client receives a backend 4xx/429 | cold HTTP P/D preserves the status and [normalizes the error body](../pd_error_handling.md) | fix the request or back off using `Retry-After`; check `warm_read_cold_retry` to confirm read failures are still retried |
| `PD response envelope too large` | non-streaming completion exceeded `max_response_bytes` | raise it (bounded) or stream the response |

## Limitations and roadmap

- Logical admission and physical KV residency are separate. A seat is not a KV lease.
- Only the verified prompt prefix is reused; generated tokens are not assumed to be present in the successor prompt (trace replay rebuilds prompts from history).
- `LocalAppend`, `Store`, joint P×D routing, batch-gain credit and event/opportunity feedback are later stages and remain off.
- Multi-Router deployments require Program ownership to be pinned to one Router; that work is not part of this feature.
- Program scheduling decisions assume fresh backend metrics; stale observations make the Router wait rather than guess.

See also: [Program scheduling internals](program-scheduling.md) for the native (non-PD) agent-aware scheduler, admission math, and calibration guidance.
