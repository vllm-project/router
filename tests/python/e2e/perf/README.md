# E2E performance tests

GPU and CPU performance scenarios live in subdirectories (each with its own
`conftest.py`, cases, and docs). They are not part of the default CI (`ready`) suite.

## Scenarios

Shared `vllm-rs serve` launches hand bound HTTP/gRPC sockets to workers advertising
`--listen-fd` and `--grpc-listen-fd` on POSIX. This keeps reserved endpoints owned
through engine initialization. Router-policy cells and the Rust gRPC performance
stack use the same helper. Python-supervised workers and the L1 mock keep their
existing launch paths. Older Rust workers emit a warning and release reservations
before launch; they still have a release/rebind race. CI currently installs
vLLM 0.30.0, so continuous handoff requires deploying a worker with both flags.

| Directory | Description |
|-----------|-------------|
| [`grpc/`](grpc/README.md) | Prefix-KV hit/miss via router + vllm-rs / vllm (rust gRPC, rust HTTP, python HTTP) |
| [`router_policy/`](router_policy/README.md) | TraceLab cold replay: workers → router → bench; cells = 3 policies × 3 concurrency levels |
| [`l1_encode/`](l1_encode/README.md) | CPU L1 encoding (`encode_ms`, `encode_reuse`); Rust mock, real tokenizer, Router L1 on/off |

## Baseline comparison

Fill in `baseline_metrics` in each case JSON with the dotted paths you want to
compare. Set each `baseline` to a positive measured value in the metric's units,
`direction` to `lower` or `higher`, and `improvement_pct` to the target percentage
change. Set `baseline` to `null` to keep a metric inactive while collecting
initial measurements on the same hardware, model, and workload settings.
`improvement_pct` may also be `null` while `baseline` is `null`. Fill in a positive
baseline and a numeric improvement target to enable comparison for that metric.

| Suite | Configured mean metrics | Units |
|---|---|---|
| `grpc` | `wave.summary.ttft_ms.avg`, `wave.summary.e2e_ms.avg` | ms |
| `l1_encode` | `wave.summary.encode_ms.avg`, `wave.summary.frontend_ms.avg` | ms |
| `router_policy` | `jct_s.mean`, `latency_s.mean` | s |

Fixed timing gates are defined by active `baseline_metrics` in the selected case.
References must be calibrated for the intended model, hardware, reference backend
or mode, and workload. Historical numbers from another configuration do not apply.
Null fixed targets are inactive
unless the suite explicitly supplies a measured reference, as described in its
suite documentation.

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

The four NVIDIA Buildkite nightly performance jobs override these local retry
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
GPU benchmark; nightly runs the three c16 cells):

```bash
export MODEL=/path/to/model
pytest tests/python/e2e/perf/router_policy/test_router_policy_scenarios.py -v
```

## l1_encode

CPU-only: a real Router and tokenizer run against the in-repo Rust gRPC mock.
Only tokenizer/config assets are downloaded; no vLLM engine or GPU is needed.
Results use a distinct `cpu_mock` backend label. See the suite README for the
existing pytest command, mock build command and tokenizer alignment.

L1 prefix encoding cache (16k, `--shape turns`). `test_qwen3_16k_l1on` and
`test_qwen3_16k_l1off` start a mock worker and Router for each arm. `-s` streams
`[mock-grpc]` and `[vllm-router]` logs. Each wave prints `encode_ms`,
`frontend_ms`, `encode_reuse`, request timing diagnostics, and its JSON path.

```bash
# Only tokenizer/config assets are needed; no model weights.
cargo build --release --bin vllm-router --example mock_vllm_rs_serve
python -m pytest -sv tests/python/e2e/perf/l1_encode/test_l1_encode.py::test_qwen3_16k_l1on -k "hit0.30 and c4"
```

Additional perf suites can be added as siblings of `grpc/` without sharing fixtures.
