# router_policy — TraceLab and AgentX cold replay, router policy × concurrency

The [Program scheduling tests](#agentx-program-scheduling) use paired HTTP replays.
The following gRPC policy matrix runs independently.

Each **scenario JSON** under `cases/` is one routing scenario. `benchmark_params.max-concurrency` is `[8]` for merged and PD cases. Pytest collects one cell per scenario, such as `pd_merge_cache_aware/c8` or `pd_disagg_cache_aware/c8`.

- **`runtime`** — paths **relative to vllm-router repo root** where applicable. **`MODEL`** overrides `runtime.model`. **`AGENTX_PYTHON`** (or `PYTHON`) overrides the pytest interpreter. The CI image runs `vllm-router` from `PATH` (`/usr/local/bin`) and `vllm-rs` from the installed `vllm` package.
- **agentinfer** — install via **`pip install …whl`** (or `uv pip install …whl`) into the **same env as pytest** (no source checkout). Replay YAML is loaded from the installed package when a cell starts. Optional: `runtime.replay_config`; optional `runtime.agent_infer` for source dev.
- **`workers`** — engine count and per-worker serve args (KV, max_model_len, optional `gpu_memory_utilization`, optional `kv_cache_metrics` / `kv_cache_metrics_sample` → vLLM `--kv-cache-metrics`, …)
- **`router_params`** — policy, gRPC, penalties, balance thresholds
- **`benchmark_params`** — `max-concurrency`, task-num, and the rest of the replay settings. pytest requires **all** replay requests to succeed and match the complete replay plan.

The merged cases run eight sessions, with serial requests within each session.
The PD cases replay 16 distinct AgentX sessions in two waves. Each wave starts
one long fan-out session and seven short serial sessions together. The second
wave starts as soon as all eight sessions in the first wave finish. The `c`
label sets the session-concurrency limit, and `max_inflight=2` caps requests
per PD session.

Example: [cases/pd_merge_kv_aware.json](cases/pd_merge_kv_aware.json).

Workers, the router, and benchmark replay use [`helpers/process.py`](../../../helpers/process.py).
The suite supplies per-case environment overrides; the shared launcher inherits
the parent environment, as it does for `perf/grpc` and `perf/l1_encode`.

For both protocols, put ordinary CLI options in `router_params` and
`workers.per_worker`. The launcher converts underscores to hyphens, emits
`true` as a bare flag, omits `false` and `null`, and serializes a nested
object as one JSON argument. For example, `"balance_abs_threshold": 5`
becomes `--balance-abs-threshold 5`. A list supplies multiple values for one
flag. With `vllm-rs`, per-worker engine options follow `--`.

Set `workers.protocol` and `router_params.protocol` to the same value.
The launcher uses the protocol and `workers.prefill_count` to build worker
URLs and P/D roles. It also owns listener ports, KV event endpoints and KV
transfer configuration. The suite translates `cpu_kv_bytes` to CPU offload
settings and maps the `kv_aware_aff` label to the `kv_aware` policy.

## AgentX Program scheduling

Run the same two pairs as the Buildkite nightly job
`router-program-scheduling-perf-e2e` in the CI image on four L4s.

```bash
python -m pytest -sv tests/python/e2e/perf/router_policy/test_program_scheduling.py
```

Use `-k pd_merge` or `-k pd_disagg` to run one pair. Each starts fresh workers
and a fresh router for the request-level `cache_aware` baseline and again
for Program scheduling. Both use Python `vllm serve` 0.30.0 over HTTP with
Qwen/Qwen3-4B-Instruct-2507 in BF16, TP1, eager execution, prefix caching,
a 40,960-token context and 12 GiB of GPU KV per worker. Set `MODEL` to a local
snapshot of the same model for offline runs.

| Configuration | Workers | Concurrent sessions | Waves |
| --- | --- | ---: | ---: |
| [Merged](program/pd_merge.json) | 4 independent HTTP workers | 16 | 1 |
| [Disaggregated](program/pd_disagg.json) | 2 Prefill producers and 2 Decode consumers with NIXL | 8 | 2 |

Both runs use `policy=cache_aware`. Each JSON describes the Program run.
The baseline omits only `enable_program_scheduling` and
`program_scheduling_config_json` from the Router options. The request hint
comes from `benchmark_params.kv_retention_ttl_seconds` in both runs.

The [pinned AgentX windows](data/README.md#serial-agentx-windows-for-program-scheduling)
contain 16 programs with eight sequential requests each. Their average prompt
length is 33,840.5 tokens. The concurrent working set is about 1.55 times
the corresponding KV pool (four merged ranks or two Decode ranks). This
deliberately tests eviction pressure. The measured 12 GiB pool has 87,376
token slots per rank with 16-token blocks. The scheduler uses 95% of that
capacity in merged mode and the full Decode capacity in PD mode. Both use
`least_program_count` and admit at most two active Programs per target.
Two maximum-length requests fit in that budget.

AgentInfer 0.2.0 sends token IDs to `/v1/completions` with a stable Program
identity per actor. Both arms compress trace gaps by a factor of 100 and
send the same explicit 0.5 s retention hint, clearing it and setting
`expected_resume=false` on the last turn. This tests request-hinted
retention and admission. PD uses the standard cold P→D path with
`pd.explicit_ttl` and no engine overlay. No automatic TTL fit is required.

Each topology must reduce **both mean session JCT and replay makespan by
at least 5%** against its own baseline. JCT includes router queueing.
Makespan spans the earliest request start through the last completion,
excluding process startup and shutdown. Both arms must finish all 16
tasks and 128 requests with matching plan fingerprints, order and exact
token counts. Every request must use the intended routing path. The test
checks positive armed TTL on the Program arm and actual external KV transfer
on both PD arms. The prompt hit rate uses the deltas of
`vllm:prompt_tokens_cached_total` and `vllm:prompt_tokens_total` over Prefill
workers only (all workers for merged).

See `run/perf/router_policy/c*-pd_*_agentx-*/pair-*/` under
`tests/python/e2e` for the two calibration files, engine and router logs,
Prometheus snapshots and `reduction_pct.json`. Positive reductions mean
faster completion. Inspect TTFT p95 alongside JCT, since admission can
delay a program's first turn. Only passing pairs publish both measurements
to `results/perf/router_policy/`. The `arm` and `router_policy` fields label
the results as `cache_aware` or `program_scheduling`. The `failed` count
includes timed-out requests, which are also counted in `timeouts`.
Running these cases on H20 reproduces the
KV budget only. Kernel speed, total device memory and transfer costs differ
from L4.

### Selecting the concurrency

Two cold pairs on four H20s with that KV budget gave the following ranges
against `cache_aware`. These are observations for this trace subset. The
L4 job computes its own paired reductions on every run.

| Layout | Mean session JCT reduction | Makespan reduction | TTFT p95 change |
| --- | ---: | ---: | ---: |
| Merged, 16 sessions | 72.8–73.3% | 65.2–67.9% | 3.9–6.6% lower |
| 2P2D, 8 sessions | 63.2–63.5% | 51.4–53.5% | 19.9–33.6% higher |

Admission delayed some first turns in both layouts, increasing TTFT p99.
In the second 2P2D run, continuation TTFT p95 fell from 19.23 s to 6.91 s
while first-turn TTFT p95 rose from 15.85 s to 53.24 s. At six concurrent
sessions a separate 2P2D pair reduced mean session JCT by 18.9% but reduced
makespan by only 0.3%, below the CI threshold.

## Run the gRPC policy matrix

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

The gRPC scenarios use the same vLLM 0.30.0 KV-event contract described in the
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

Each gRPC case filename and its JSON `id` use the same scenario name. The loader keeps
that name in `scenario` and adds concurrency to the run-directory ID so concurrent
cells have separate output files.

| Scenario | Routing policy | Topology |
| --- | --- | --- |
| `pd_merge_cache_aware` | `cache_aware` | `pd_merged` |
| `pd_merge_kv_aware` | `kv_aware` | `pd_merged` |
| `pd_merge_kv_aware_affinity` | `kv_aware_aff` | `pd_merged` |
| `pd_disagg_cache_aware` | `cache_aware` | `pd_disaggregated` |
| `pd_disagg_kv_aware` | `kv_aware` | `pd_disaggregated` |

Result JSON includes `scenario`, `topology`, and `router_policy`. The existing
`arm` field also identifies the routing policy for historical consumers.
Publication requires a nonempty string `scenario`. Calibration files with a
missing or invalid scenario stay in the cell directory and are not copied to
the results directory. The routing policy is never used as a scenario fallback.
The dashboard uses policy and topology to retain historical merged series and
match each disaggregated policy with a disaggregated cache-aware baseline.
The dashboard compares mean JCT, mean request latency, and mean TTFT for
`kv_aware` relative to `cache_aware` on the PD workload. TPOT is a diagnostic
metric.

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
uses eight sessions and 28 requests. Disaggregated AgentX uses 16 source
sessions and 34 source requests, each replayed once.
Source counts and the planned source identities must both match, so a
shortened import cannot pass by repeating one of its remaining sessions. An
explicit merged TraceLab URL override is checked against its own inventory and plan. Counts and
failure reasons are recorded in `replay_validation` in `calibration.json`.
For pinned AgentX, each wave must also preserve its native fork. Both long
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
  `cache_aware` and `kv_aware` sequentially in one `l4_4` job.
  The two scenarios share a 180-minute timeout and artifact upload. The
  timeout remains provisional until measured on four L4s.
- `router-program-scheduling-perf-e2e` runs the two [HTTP Program
  comparisons](#agentx-program-scheduling) sequentially on `l4_4` with a
  shared 150-minute timeout.

### gRPC policy jobs

The PD cases use two prefill workers and two decode workers, each on its own
GPU, with Rust gRPC frontends and NIXL KV transfer. Set `workers.prefill_count`
to the number of prefill workers. The remaining workers decode. Merged cases
use the default `prefill_count=0`. Both jobs reserve 12 GiB GPU KV per worker;
merged cases use `max_model_len=32768`, while PD cases use
`max_model_len=65536` and `max_num_seqs=8`. Both jobs run on four L4 GPUs. No
case uses CPU offload.

The CI image supplies `agentinfer==0.2.0`, vLLM 0.30.0, NIXL, and the Rust
router. Merged cases use `data/tracelab-ci-uniform-28.jsonl` (eight sessions,
28 requests). The two PD cases share `data/agentx-l4-pd-decode-c8.jsonl` (16
source sessions, 34 source requests) with `trace_type=agentX`, `/v1/completions`,
and `gap_scale=0.002`. They pin `sample_seed=4773` and use `task_waves=true`
to run consecutive groups of eight from the replay plan. AgentInfer's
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

Run the two PD scenarios with four CUDA GPUs that can hold the model,
12 GiB of KV cache per GPU, and runtime overhead (for example, four L4s).

```bash
python -m pytest -sv tests/python/e2e/perf/router_policy/test_router_policy_scenarios.py -k 'pd_disagg and c8'
```

Earlier TraceLab runs of cache-aware and KV-aware affinity passed on two L20
GPUs with one prefill worker, one decode worker, and all 28 requests successful.
Those runs used the vLLM native sampler because FlashInfer CUDA compilation
failed in the test container. The PD slice writes `c8_t16.json` under the
existing `pd_disagg_*` scenarios. The earlier
[AgentX results](https://github.com/vllm-project/router/pull/615#issuecomment-7270981617)
used `c6_t6` and represent a different workload.
