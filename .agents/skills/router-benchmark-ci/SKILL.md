---
name: router-benchmark-ci
description: Add or maintain a persistent vLLM Router benchmark case in an existing CPU or real-worker performance harness. Use for scenario manifests, test selection, performance CI coverage, and result artifacts.
---

# Maintain Router benchmark cases

State what regression the case should expose, the behavior it exercises, and
the artifact a later reader should inspect. Use
[router-perf-optimization](../router-perf-optimization/SKILL.md) for one-off
diagnosis or for estimating an optimization's impact.

## Choose the existing harness

- For Router-only work, extend [Router CPU overhead](../../../docs/benchmarks/router_overhead.md)
  or the [gRPC frontend](../../../docs/benchmarks/grpc_frontend_l0.md) harness.
  Reuse the existing corpus, Criterion group, or Rust test target as applicable.
  A mock worker covers Router timing and dispatch.
- For worker behavior or end-to-end timing, use the matching
  [E2E suite](../../../tests/python/e2e/perf/README.md). Use `grpc/` for
  prefix-KV transport, `l1_encode/` for prefix encoding, and `router_policy/`
  for policy or topology under replay. Start with that suite's case loader,
  case manifests, and documented workload data. Extend the runner only when
  those inputs cannot express the intended case.

## Define and collect the case

1. Give the case a stable ID and specify the relevant route, model and backend,
   worker topology, workload or trace slice, concurrency or offered load,
   warmup, and measured request count. Reuse checked-in or pinned inputs.
   Check that the loader's resolved defaults produce the intended workload.
2. Run the available loader or fixture checks. For Python, use
   `python -m pytest --collect-only -q` with the suite path and the same case
   selector and `-k` expression as the intended invocation. `--perf-case`
   belongs to `tests/python/e2e/perf/grpc`. Verify the selected IDs and count.
   For a Rust target, verify its registration in [Cargo.toml](../../../Cargo.toml)
   and use the harness's existing list or build check when available.
3. If the case is intended for CI, inspect [test-nightly.yml](../../../.buildkite/test-nightly.yml)
   and the [Buildkite guide](../../../.buildkite/README.md). Match the actual
   job command, selectors, worker count and hardware, image and prerequisites,
   trigger, and artifact globs. A locally discoverable case may fall outside
   the job's filter. Change job selection only when CI coverage is requested.

## Verify the published result

Inspect a minimum representative run when the necessary environment is
available. Record the invocation, revisions and effective case parameters.
Check that the result JSON is complete and that request successes, failures
and timeouts are accounted for separately from the sample count of each
latency metric. Retain failed-run logs and diagnostic artifacts. For E2E cases,
check that successful result files land under `tests/python/e2e/results/perf/`
where the dashboard and the selected job's artifact glob can find them.

Report which checks were performed, which lane selects the case, and what
evidence remains unavailable. Collection proves selection. A complete result
proves the case produced the required measurements. Treat a performance
threshold as a separate change that needs repeated evidence on its named lane.
