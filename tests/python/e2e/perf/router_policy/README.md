# router_policy — TraceLab and AgentX cold replay, router policy × concurrency

Each **scenario JSON** under `cases/` is one routing scenario. `benchmark_params.max-concurrency` is `[8]` for merged and PD cases. Pytest collects one cell per scenario, such as `pd_merge_cache_aware/c8` or `pd_disagg_cache_aware/c8`.

- **`runtime`** — paths **relative to vllm-router repo root** where applicable. **`MODEL`** overrides `runtime.model`. **`AGENTX_PYTHON`** (or `PYTHON`) overrides the pytest interpreter. The CI image runs `vllm-router` from `PATH` (`/usr/local/bin`) and `vllm-rs` from the installed `vllm` package.
- **agentinfer** — install via **`pip install …whl`** (or `uv pip install …whl`) into the **same env as pytest** (no source checkout). Replay YAML is loaded from the installed package when a cell starts. Optional: `runtime.replay_config`; optional `runtime.agent_infer` for source dev.
- **`workers`** — engine count and per-worker serve args (KV, max_model_len, optional `gpu_memory_utilization`, optional `kv_cache_metrics` / `kv_cache_metrics_sample` → vLLM `--kv-cache-metrics`, …)
- **`router_params`** — policy, gRPC, penalties, balance thresholds
- **`benchmark_params`** — `max-concurrency`, task-num, and the rest of the replay settings. pytest requires **all** replay requests to succeed and match the complete replay plan.

The merged TraceLab cases run eight sessions, with serial requests within each session.
The original cache-aware and KV-aware PD cases replay 16 distinct AgentX sessions in two waves. Each wave starts
one long fan-out session and seven short serial sessions together. The second
wave starts as soon as all eight sessions in the first wave finish. The `c`
label sets the session-concurrency limit, and `max_inflight=2` caps requests
per PD session. The bypass comparison runs one wave of eight session prefixes.

Example: [cases/pd_merge_kv_aware.json](cases/pd_merge_kv_aware.json).

Workers, the router, and benchmark replay use [`helpers/process.py`](../../../helpers/process.py).
The suite supplies per-case environment overrides; the shared launcher inherits
the parent environment, as it does for `perf/grpc` and `perf/l1_encode`.

## Run

### Worker startup ports

The suite leases worker API, KV-event, handshake, NIXL side-channel and Router
ports outside the system's ephemeral range. File locks stay held through stack
teardown, including the model-loading period after TCP reservations are released.
Functional tests use the same allocator. Cooperating processes must share the
lease directory; `KV_AWARE_PORT_LEASE_DIR` selects an override.

An early nonzero worker exit with an address-in-use diagnostic can restart the
worker batch with fresh ports, at most three launches within the original startup
deadline. Other failures and live-process timeouts fail immediately. HTTP health
must belong to the launched process or its children. Failed attempt logs use an
`.attempt-1` or `.attempt-2` suffix; `ports.json`, current command files and replay
configuration describe the final attempt. This uses existing vLLM arguments and
does not require a worker version upgrade. Unrelated explicit binders can still
race with a released TCP reservation; the file locks coordinate participating
test processes, and bounded retry handles observed bind failures.

```bash
export MODEL=Qwen/Qwen3-4B-Instruct-2507   # or local model dir
# optional if pytest’s python is not the CI image venv:
# export AGENTX_PYTHON=/path/to/.venv/bin/python

pytest tests/python/e2e/perf/router_policy/test_router_policy_scenarios.py -v
```

One concurrency / policy. `-sv` shows worker, router, and replay lines on stderr:

```bash
pytest tests/python/e2e/perf/router_policy/test_router_policy_scenarios.py -sv -k 'pd_merge_kv_aware/c8'
```

## Artifacts layout

Performance JSON and the run directory are separate. The nightly dashboard copies `tests/python/e2e/results` only.

- `tests/python/e2e/results/perf/router_policy/<scenario>_<run_suffix>/c<concurrency>_t<task_num>.json` — copy of `calibration.json` when the cell is ok. One directory per scenario and session; one file per concurrency. The `concurrency` / `task_num` fields match the file name.
- `tests/python/e2e/run/perf/router_policy/<case_id>-<run_suffix>/` — cell files. Nightly uploads the complete cell directories matched by `run/perf/router_policy/c*-*/**/*`, including replay results, logs, Prometheus snapshots, and command files. The generated replay wrapper (`replay_entry.py`, including compatibility and scheduling patches) is retained beside its command and logs after cleanup and uploaded for diagnosis and reproduction. The same stdout is also printed (`[engineN]`, `[vllm-router]`, `[replay]`).

Before starting workers, the pytest process checks the configured local model
directory or looks for a complete snapshot in the Hugging Face cache. On a
cache miss, it downloads the snapshot and checks the required files before
launching the workers and Router with its local path. Later cells reuse the
cached snapshot. In P/D cells the workers advertise that path and replay sends
it as the request model so Router can match it to the workers' gRPC KV indexes.
Merged cells use the configured served model name.
For a custom Hugging Face model ID, pytest resolves the revision and file list
once per model in the process and checks that the snapshot contains those files.
Use a local model directory to run with a custom model offline.
CI points `HF_HOME` at its mounted model cache. Workers also inherit
`XDG_CACHE_HOME`, `VLLM_CACHE_ROOT`, and `TRITON_CACHE_DIR`.

`<run_suffix>` is local time `YYYYMMDD_HHMMSS` (same format as grpc and l1_encode) unless you set **`AGENTX_RUN_SUFFIX`** (same suffix for all cells in one matrix, e.g. `export AGENTX_RUN_SUFFIX=20251029_171300`). The run directory is generated automatically from the case ID and run suffix.

With an active baseline, each execution writes its attempts under a new
`execution-<id>/` directory within the cell directory. A rerun with the same
suffix gets its own attempt files and retains the earlier execution's artifacts.

Prometheus snapshots are saved under `before/`, `after/`, and `metrics/<elapsed_seconds>/` (approximately every 60 seconds during replay). They are uploaded with the cell directory for diagnosis. Replay logging uses the shared process stdout tee; cleanup joins the reader thread before closing the log.

Before replay, the cell runner **removes `result/`** if it already exists. The cell **fails if replay exit code ≠ 0**.

**Ports**: HTTP, gRPC, and the router use OS-assigned ports held until that process starts. KV event PUB/replay use a free port in **25100–25299**, also held until that worker starts. This vLLM reports the configured endpoint unchanged, so `tcp://*:0` comes back as port 0 and the router rejects it. After each worker is healthy, the runner calls gRPC `Control.GetKvEventSources` and fails the cell if an advertised endpoint still uses port 0. Between pytest cells, default **`AGENTX_CELL_GAP_SEC=5`**; before allocate, **`AGENTX_PORT_SETTLE_SEC=2`**. Do not run multiple matrix jobs on one host in parallel.

Worker and router processes are started with `helpers/process.py` (`launch_worker` once per worker, then `launch_router`). Pytest hides the stderr stream unless the invocation uses **`-sv`**.

All workers are launched before the shared
`tests.python.helpers.process.wait_workers_ready()` checks their HTTP health,
so model loading and compilation on different GPUs can overlap. They share one
1,800-second startup deadline; startup failure stops every worker already
launched. Each policy cell still starts fresh engines and a fresh router,
preserving a cold KV cache for each replay. `ENGINES_READY` and `ROUTER_READY`
report startup time. In `calibration.json`, `wall_seconds` includes startup
and cleanup, while `makespan_seconds` is the measured request window.
The 180-minute PD budget is provisional until measured on the four-L4 lane.

All seven scenarios use the same vLLM 0.30.0 KV-event contract described in the
[KV-aware worker requirements](https://github.com/vllm-project/router/blob/main/docs/load_balancing/kv_aware.md#worker-requirements).
Each case sets `workers.per_worker.prefix_caching_hash_algo` to `sha256_cbor`;
the launcher passes `--prefix-caching-hash-algo sha256_cbor` after the `vllm-rs`
`--` separator. Workers receive `VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=0` so events
carry complete 32-byte hashes. Every worker start gets a fresh UUID topic in
`--kv-events-config`, alongside the reserved live and replay endpoints. This
also applies to both Prefill and Decode in PD cells. The newer `instance_topic`
option is not used because vLLM 0.30.0 does not support it. The effective flags
and topic are retained in `engine*.log.command.json`.

When replay exits, [`log_summary.py`](log_summary.py) writes **`calibration.json`** (TTFT, TPOT, JCT, concurrency, task count, and the other cell stats); when the cell is ok, the same JSON is copied to `tests/python/e2e/results/perf/router_policy/<scenario>_<run_suffix>/c<concurrency>_t<task_num>.json` and prints **`--- cell summary ---`**, **`STATS`**, and **`ARTIFACTS`** on stdout. Quantile blocks (`ttft_s`, `tpot_ms`, `jct_s`) include `n`, the actual number of samples used for that metric, which can differ from `success`. TTFT excludes missing timings; TPOT also excludes missing latency and outputs with at most one token. JCT counts the duration samples used; precomputed JCT preserves `n` or `count`, or reports `n: null` when unknown. Empty sample sets report `n: 0`. Cell-level request counts remain in `requests` and `success`. **`ARTIFACTS`** lists the run directory and the results JSON path (`results_json`). Workers and the router are stopped after that.

Layout matches **`perf/grpc`**: case JSON + [`case_loader.py`](case_loader.py) + [`stack_launcher.py`](stack_launcher.py). [`log_summary.py`](log_summary.py) writes the stats and prints the cell summary.

The `log_summary.py` regression tests exercise its public calibration and
publication APIs on CPU without model weights:

```bash
python -m pytest tests/python/unit/test_router_policy_log_summary.py -q
```

The scenario test module and its inline validation run through the nightly
GPU replay jobs, selecting merged and disaggregated c8 cells separately.

## Results schema

Each case filename and its JSON `id` use the same scenario name. The loader keeps
that name in `scenario` and adds concurrency to the run-directory ID so concurrent
cells have separate output files.

| Scenario | Routing policy | Topology |
| --- | --- | --- |
| `pd_merge_cache_aware` | `cache_aware` | `pd_merged` |
| `pd_merge_kv_aware` | `kv_aware` | `pd_merged` |
| `pd_merge_kv_aware_affinity` | `kv_aware_aff` | `pd_merged` |
| `pd_disagg_cache_aware` | `cache_aware` | `pd_disaggregated` |
| `pd_disagg_kv_aware` | `kv_aware` | `pd_disaggregated` |
| `pd_disagg_kv_aware_bypass_baseline` | `kv_aware` | `pd_disaggregated` |
| `pd_disagg_kv_aware_bypass` | `kv_aware_bypass` | `pd_disaggregated` |

Compare `pd_disagg_kv_aware_bypass` with `pd_disagg_kv_aware_bypass_baseline` on the same
AgentX replay. Both use `--policy kv_aware` with affinity off. The bypass case
adds `--pd-bypass-policy short_suffix --pd-bypass-d-max-tokens 4096`.
The selected Decode must still be idle and
have a verified prefix. Inspect `router_policy_checks.bypass` in
`calibration.json` for accepted and skipped counts. A replay with only
skips cannot demonstrate a bypass speedup. No speedup threshold is set.

Result JSON includes `scenario`, `topology`, and `router_policy`. The existing
`arm` field also identifies the routing policy for historical consumers.
Publication requires a nonempty string `scenario`. Calibration files with a
missing or invalid scenario stay in the cell directory and are not copied to
the results directory. The routing policy is never used as a scenario fallback.
Use `scenario` and the workload to match results. The original KV-aware
case and the bypass baseline share a policy and topology but use different
traces. Compare the two `c8_t8.json` bypass results separately from the
`c8_t16.json` cache-aware vs KV-aware comparison and historical bypass runs.

A cell must have successful requests and valid TTFT, TPOT, and JCT measurements
before it publishes a result. Every metric needs finite, nonnegative mean,
p50, p95, and p99 values. A known sample count must be positive. Precomputed
JCT aggregates with an unknown count (`n: null`) remain supported. Failed
measurement checks are recorded in `missing_latency_metrics` and fail the cell.
Both layouts prefer AgentInfer's session/task aggregate at
`summary.json` -> `tasks.duration_seconds` over request or setup durations.
PD cells require that aggregate: missing, malformed, or invalid session JCT
fails the cell and prevents publication even if every request has a duration.
The available measurements remain in `calibration.json`. Only merged legacy
results may use older summary formats or per-request durations when the session
aggregate is absent.
TTFT requires one valid sample per successful request. TPOT requires one valid
sample per successful request with more than one output token; its expected
count includes requests with missing or invalid timing fields. Individual timing
values must be numeric, finite, nonnegative, and TPOT also requires latency to be
at least TTFT. Zero timings are valid. `latency_coverage` records `expected` and
`actual` sample counts for both metrics. Incomplete coverage sets `ok=false`,
records the affected metrics in `incomplete_latency_metrics`, and prevents
dashboard publication. The console diagnostic includes each actual/expected
count; `calibration.json` retains the available samples for diagnosis. These
are measurement-completeness checks. See [baseline comparison](../README.md#baseline-comparison)
for the optional performance checks and retry settings.
Every applicable failure reason is printed as a separate `DIAGNOSTIC` line,
including replay, measurement, completeness, KV-index, and final-snapshot errors.
These checks apply to both merged and disaggregated cells. A replay with all
requests successful still fails if no valid TPOT samples remain (for example,
all outputs have at most one token) or JCT durations are unavailable. Its
`calibration.json` is retained for diagnosis.
The initial `before` metrics snapshot fails fast. The final `after` snapshot
collects endpoint failures in `snapshot_errors` and continues scraping the
remaining endpoints. Any final-snapshot error sets `ok=false` and prevents
publication, while replay statistics and validation are retained in calibration.
Worker counters and cache ratios are `null` when required snapshot files are
unavailable.

Before publication, `replay_validation` checks the persisted requests against
AgentInfer's `result/replay-source-analysis.json` and `result/replay-plan.json`,
which are written before measured requests start. Each planned task must contain
all measured request keys from its source session. The configured task count,
runtime session IDs, and request IDs must be valid; the pinned
cases must cover each source session once. Only `request` nodes produce measured
request rows.

Actual rows must have nonempty, globally unique `request_id` values and exactly
match the planned `(session_id, request_id)` pairs. Missing or extra rows, wrong
IDs, duplicates, and missing or malformed plan/source artifacts fail the cell
and prevent dashboard publication. Pinned workload counts are fixed independently
of the importer, source analysis, plan, and measured rows. Merged TraceLab
uses eight sessions and 28 requests. The original PD pair uses 16 sessions
and 34 requests. The bypass pair uses eight prefixes and 38 requests.
Source counts and the planned source identities must both match, so a
shortened import cannot pass by repeating one of its remaining sessions. An
explicit merged TraceLab URL override is checked against its own inventory and plan. Counts and
failure reasons are recorded in `replay_validation` in `calibration.json`.
For the original PD pair, each wave must also preserve its native fork. Both long
requests must follow the same priming request, with no dependency between them.

Merged `kv_aware` / `kv_aware_aff` cells and disaggregated `kv_aware` cells also
validate router activity from the existing `after/router.prom` snapshot,
scraped from the router's dedicated Prometheus port after replay. Each cell
starts a fresh router, so these counters belong to that cell. The runner checks
snapshot HTTP status codes before saving metrics.

- Index liveness requires a nonzero
  `vllm_router_kv_placement_lookups_total{result="hit"}` or `result="miss"`.
  `index_unavailable`, `missing_tokens`, other fallback results, and nonzero
  `vllm_router_kv_routing_inputs_total` alone do not prove a verified index was
  queried. A miss is valid activity; a cache hit is not required.
- Merged affinity cells require a nonzero regular-router counter:
  `vllm_router_prefix_routing_decisions_total{policy="kv_aware",stage="regular",outcome="sticky_hit"}`.
  Merged routing has no separate Decode-stage affinity counter.
- `cache_aware` cells skip both checks.

Counts and diagnostic errors are recorded in `router_policy_checks`. Missing,
zero, or invalid required counters fail the cell before dashboard publication,
even if every request succeeded. Index failures point to KV event subscriptions
and the engine's `sha256_cbor` discovery contract (see #493). The activity checks
use the existing replay and metrics snapshots.

The `prefill` block reports interval metrics computed once in
`write_calibration()` from the existing `before/` and `after/` Prometheus
snapshots. PD cells include only workers before `workers.prefill_count`;
merged cells include all workers, which also perform Prefill.

| Field | Meaning |
| --- | --- |
| `prefill.prefix_cache_hit_rate` | Sum of Prefill `prefix_cache_hits_total` deltas divided by the sum of `prefix_cache_queries_total` deltas. Worker percentages are not averaged. |
| `prefill.new_prompt_tokens` | Sum of Prefill `prompt_tokens_by_source_total{source="local_compute"}` deltas, the actual locally computed prompt tokens. |
| `prefill.new_prompt_tokens_max_mean` | Maximum per-worker new prompt tokens divided by their mean. |
| `prefill.workers` | Worker indices and individual token-counter deltas, including new prompt tokens per worker. |
| `prefill.unavailable_metrics` | Fields unavailable because a counter is missing, invalid, or reset between snapshots. |

Counter label series are summed within each worker. The `local_cache_hit` and
`external_kv_transfer` source series are excluded from locally computed tokens.
The counter definitions follow [vLLM 0.30.0](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/metrics/stats.py).
An aggregate is `null` if any contributing worker is unavailable. Zero counters
stay zero; a hit rate with no queries or skew with no new tokens is `null`.
These fields are report-only by default. A case can use `baseline_metrics` to
set a required improvement on an aggregate. The result publisher copies the same
`calibration.json`, including this block, without recomputing any metrics.

The historical `cache_hit_rate` field remains the cumulative, all-worker cache
lookup ratio. The new `prefill.prefix_cache_hit_rate` uses Prefill interval
counters.

## Buildkite nightly (L3)

The router policy steps in [`.buildkite/test-nightly.yml`](../../../../../.buildkite/test-nightly.yml)
use four co-located GPUs per job.

- `router-policy-perf-e2e` selects `pd_merge and c8` and runs the three merged
  scenarios on `l4_4`.
- `router-policy-pd-disagg-perf-e2e` selects `pd_disagg and c8` and runs
  the original policy pair and the bypass pair sequentially in one `l4_4` job.
  The four scenarios share a 180-minute timeout and artifact upload. The
  timeout remains a budget; total runtime needs measurement on the actual
  four-L4 lane. Failures in either router policy job fail the Buildkite build.

The PD cases use two prefill workers and two decode workers, each on its own
GPU, with Rust gRPC frontends and NIXL KV transfer. Set `workers.prefill_count`
to the number of prefill workers. The remaining workers decode. Merged cases
use the default `prefill_count=0`. Both jobs reserve 12 GiB GPU KV per worker;
merged cases use `max_model_len=32768`, while PD cases use
`max_model_len=65536` and `max_num_seqs=8`. Both jobs run on four L4 GPUs. No
case uses CPU offload.

The CI image supplies `agentinfer==0.2.0`, vLLM 0.36.0, NIXL, and the Rust
router. Merged cases use `data/tracelab-ci-uniform-28.jsonl` (eight sessions,
28 requests). The original PD cases share `data/agentx-l4-pd-decode-c8.jsonl` (16
source sessions, 34 source requests) with `trace_type=agentX`, `/v1/completions`,
and `gap_scale=0.002`. They pin `sample_seed=4773` and use `task_waves=true`
to run consecutive groups of eight from the replay plan. The bypass pair
uses the same settings with `data/agentx-l4-pd-bypass-c8.jsonl` and
`task-num=8` for a single wave. AgentInfer's
`replay_agentX.yaml` supplies the matching token-ID replay settings. See
[data provenance and reproduction](data/README.md).

The pytest runner prepares the trace once per cell before starting workers.
PD cases verify `runtime.trace_sha256` against the bundled slice. Hashing
normalizes CRLF to LF without rewriting the trace; other content changes still
fail the digest check. Unpinned
merged cases check the local file or download optional `TRACELAB_JSONL_URL`
as `trace.jsonl` beside the attempt directories, or directly in the cell
directory for runs without active baselines. Every attempt reuses that file.
Pinned PD cases always use the verified local trace. Downloads replace the
cell's trace atomically, and failures stop the cell before GPU processes start.
Local pytest runs use the same setup.

Run the four PD scenarios with four CUDA GPUs that can hold the model,
12 GiB of KV cache per GPU, and runtime overhead (for example, four L4s).

```bash
python -m pytest -sv tests/python/e2e/perf/router_policy/test_router_policy_scenarios.py -k 'pd_disagg and c8'
```

Earlier TraceLab runs of cache-aware and KV-aware affinity passed on two L20
GPUs with one prefill worker, one decode worker, and all 28 requests successful.
Those runs used the vLLM native sampler because FlashInfer CUDA compilation
failed in the test container. The original PD slice writes `c8_t16.json` under the
existing `pd_disagg_*` scenarios. The earlier
[AgentX results](https://github.com/vllm-project/router/pull/615#issuecomment-7270981617)
used `c6_t6` and represent a different workload.

## Independent AgentX runs

Nightly runs `router-program-perf-e2e`, `router-smg-perf-e2e` and
`router-dynamo-perf-e2e` in separate four-L4 jobs. Filtered PR builds select
all three for changes to their shared inputs and admission code. Each runs both layouts with
Qwen3-4B-Instruct-2507, the CI image?s vLLM version and 12 GiB of GPU KV per worker.
The default pytest selection keeps the seven existing Router cases.

Run Router with Program admission and KV-aware binding using
`python -m pytest -sv tests/python/e2e/perf/router_policy/test_router_policy_scenarios.py --program`.
The [merged](cases/pd_merge_program_kv_aware.json) and
[disaggregated](cases/pd_disagg_program_kv_aware.json) cases reuse the
competitor workloads. Capacity-first binding limits each target to two active
programs in merged mode and four in split mode. Each returning actor requests
two seconds of KV retention between turns and releases its seat on its last turn.
Calibration checks dispatch counts, retention, stored KV events and placement lookups.

Run from the repository root in a fresh NVIDIA CI container with four GPUs.
Set `competitor` to `smg` or `dynamo` before installing the corresponding packages.

```bash
competitor=smg
bash tests/python/e2e/perf/router_policy/competitors/install.sh "$competitor"
python -m pytest -sv tests/python/e2e/perf/router_policy/test_router_policy_scenarios.py --competitor "$competitor"
```

Each layout has one workload for all three implementations. The manifest inherits the
runtime, benchmark and workers from `workload_from`. The `competitors` map sets
the dashboard policy label for the selected competitor.

- [Merged](cases/pd_merge_competitors.json) replays 64 requests on four workers
  with a 65,536-token context. The existing merged Router series uses
  TraceLab and is a different workload.
- [Disaggregated](cases/pd_disagg_competitors.json) uses the existing Router
  AgentX trace with 34 requests on two prefill and two decode workers using NIXL.
  All three implementations use eager execution and 16-token blocks in both
  layouts. The original Router cases keep their own worker settings.

Both run two waves of eight sessions. SMG uses its vLLM gRPC servicer and
native generation API. Dynamo attaches sidecars to the usual vLLM Rust workers.
The result reports two rates with the same numerator, generated trace tokens.
`throughput_tok_s` uses the window from the first generation start to the
last generation response. This includes time spent waiting between waves.
`replay_throughput_tok_s` uses `replay_seconds`, extending the window through
the last Dynamo session-final response. `control_requests` counts those extra
calls. Router and SMG send none, so its two rates match. Dynamo requires one successful
session-final per distinct session and actor pair. Missing, duplicate, failed
or unexpected controls leave the control count and full replay rate null.
Incomplete timing also leaves the full rate null. The generation rate remains
independent of the control log.

For SMG, `cache_hit_rate` and `prefill.prefix_cache_hit_rate` report the
fraction of prompt tokens served from the prefix cache. Divide the summed
`smg_servicer_prompt_tokens_cached_total` deltas by the summed
`smg_servicer_prompt_tokens_total` deltas across Prefill workers (all workers
when merged). This differs from vLLM's cache-query counters. SMG does not
report local compute tokens, so its `new_prompt_tokens` and skew stay null.

`worker_requests` measures successful completions at each worker, including
control traffic and retries that reached the engine. SMG counts only `stop`
and `length` finishes. Router Program and Dynamo exclude vLLM attempts with `finished_reason`
set to `abort` or `error`. A missing counter yields null for that worker.

Each successful cell publishes its own JSON to
`tests/python/e2e/results/perf/router_policy/`. Compare the series on the
dashboard by topology and policy. Check the trace SHA-256, worker settings
and replay parameters before comparing results from different runs.

The merged slice uses four consecutive requests per session from the same
[pinned AgentX source](data/README.md) as the disaggregated slice.
Regenerate it with `python tests/python/e2e/perf/router_policy/data/extract_agentx_merge_ci.py traces.jsonl`.
