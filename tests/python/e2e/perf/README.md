# E2E performance tests

GPU-backed performance scenarios live in subdirectories (each with its own
`conftest.py`, cases, and docs). They are not part of the default CI (`ready`) suite.

## Scenarios

| Directory | Description |
|-----------|-------------|
| [`grpc/`](grpc/README.md) | Prefix-KV hit/miss via router + vllm-rs / vllm (rust gRPC, rust HTTP, python HTTP) |
| [`router_policy/`](router_policy/README.md) | TraceLab cold replay: workers → router → bench; cells = 3 policies × 3 concurrency levels |
| [`l1_encode/`](l1_encode/README.md) | L1 prefix encoding cache (`encode_ms`, `encode_reuse`); one worker, router L1 on then L1 off |

## Baseline comparison

Fill in `baseline_metrics` in each case JSON with the dotted paths you want to
compare. Set each `baseline` to a positive measured value in the metric's units,
`direction` to `lower` or `higher`, and `improvement_pct` to the target percentage
change. Set `baseline` to `null` to keep a metric inactive while collecting
initial measurements on the same hardware, model, and workload settings. A
positive value enables comparison for that metric.

| Suite | Configured mean metrics | Units |
|---|---|---|
| `grpc` | `wave.summary.ttft_ms.avg`, `wave.summary.e2e_ms.avg` | ms |
| `l1_encode` | `wave.summary.encode_ms.avg`, `wave.summary.frontend_ms.avg` | ms |
| `router_policy` | `jct_s.mean`, `latency_s.mean` | s |

The fixed Rust gRPC baselines come from the dashboard's historical **Python HTTP**
reference means for Qwen3.8-27B. The L1 On baselines come from the **L1 Off**
reference means for Qwen3-0.6B. The dashboard analysis used matching loads from
the October 30 through November 28, 2026 window. The configured percentages
compare each candidate with its reference backend or mode for that load.

For example, the following router-policy configuration requires mean JCT below
`9.5` seconds and mean latency below `0.9` seconds in the same replay.

```json
{
  "retry": 2,
  "baseline_metrics": {
    "jct_s.mean": {"baseline": 10, "direction": "lower", "improvement_pct": 5},
    "latency_s.mean": {"baseline": 1, "direction": "lower", "improvement_pct": 10}
  }
}
```

By default, each attempt must improve every configured metric by **more than**
its percentage. Set `allow_equal: true` on a metric to accept an improvement
equal to its target. With `improvement_pct: 0` and `allow_equal: true`, matching
or improving on the baseline passes. By default, a negative percentage permits
a regression of less than that magnitude. For example,
`improvement_pct: -5` with `direction: "lower"` requires a result below 105% of
its baseline. `retry: 2` allows up to three measurements in total.
`retry: 0` checks the first attempt only. Existing functional checks still fail
immediately. After the last attempt misses its targets, pytest fails the case and
prints the metrics that missed.

The three NVIDIA Buildkite nightly performance jobs override these local retry
counts: they measure each scenario once, then request at most one job retry for
pure performance-threshold failures. The new allocation resumes only failed or
unfinished pytest scenarios and restores earlier passed results. Functional
failures, invalid metrics and mixed failures do not automatically retry. See
[performance job retries](../../../../.buildkite/README.md#shared-hardware-retry)
for the manifest, artifact and fallback behavior. New job allocations can still
land on the same physical machine.

For gRPC and L1 Encode, list each load separately in `bench.waves` when its
metrics have different baselines. Set `hit_rate`, `concurrency`, `requests`, and
`baseline_metrics` on the same entry. Wave baselines apply to runs that match
the case's model, tokenizer, input token count, and maximum output tokens, with
warmup on. The reference tokenizer defaults to the case's model. gRPC cases
can also specify a reference tokenizer with the case's existing `model_dir` field.
Other runs use the case-level baseline settings, if any, and save their results
under `run/perf/` for diagnosis. Passing measurements with matching workloads
also enter the dashboard directory. The `bench.hit_rates` matrix form supports
cases that share the same load definitions across hit rates.

Nightly Buildkite uploads measured attempts with active baselines, failed
measurements, and diagnostic runs from `tests/python/e2e/run/perf/`.
The comparison report records the baseline, actual value, required improvement,
whether equality is allowed, actual improvement, and pass status for each metric.
The gRPC and L1 suites write `attempt-<number>.json` for each wave. Router-policy
attempts keep `calibration.json`, replay files, and logs under
`execution-<id>/attempt-<number>/`. The first passing attempt writes the dashboard
JSON under `tests/python/e2e/results/perf/`.

Nightly selects 14 scenarios in three jobs: four merged router-policy scenarios
(three gRPC policies plus Python HTTP cache-aware), two disaggregated policy
scenarios, and eight L1 on/off waves. The standalone `grpc-perf-e2e` job has
been removed; `grpc/` remains available for manual prefix-KV measurements. The
new HTTP replay uses the same model and TraceLab workload as merged gRPC, rather
than the former 27B/128K prefix-KV workload.

## grpc

Run the gRPC suite (**must** target `perf/grpc`: `--perf-case` is registered only in
`grpc/conftest.py`, not in this directory):

```bash
export MODEL=/path/to/model
python -m pytest -sv tests/python/e2e/perf/grpc --perf-case=rust_grpc
```

## router_policy

Configure paths in each scenario JSON under `router_policy/cases/` (see
[`router_policy/README.md`](router_policy/README.md)). Run only that file (manual
GPU benchmark; nightly selects merged c8 HTTP/gRPC and disaggregated c8 cells):

```bash
export MODEL=/path/to/model
pytest tests/python/e2e/perf/router_policy/test_router_policy_scenarios.py -v
```

## l1_encode

L1 prefix encoding cache (16k, `--shape turns`). `test_qwen3_16k_l1on` and `test_qwen3_16k_l1off` are separate tests. Each starts one worker and one router and keeps them for that test's hit rates and concurrencies. `-s` streams `[vllm-rs]` and `[vllm-router]` logs. Each scenario prints its wave `ttft_ms`, `e2e_ms`, `encode_ms`, `frontend_ms`, and JSON path.

```bash
# MODEL defaults to Qwen/Qwen3-0.6B; set it to a local directory to override
python -m pytest -sv tests/python/e2e/perf/l1_encode/test_l1_encode.py::test_qwen3_16k_l1on -k "hit0.30 and c4"
```

Additional perf suites can be added as siblings of `grpc/` without sharing fixtures.
