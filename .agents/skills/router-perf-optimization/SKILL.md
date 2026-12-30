---
name: router-perf-optimization
description: Diagnose vLLM Router performance regressions, choose a benchmark, and test routing, frontend, transport, or cache optimization candidates against a reproducible baseline.
---

# Optimize vLLM Router performance

Start with the operator's decision and the available run artifacts. Identify
the primary metric, workload, and acceptable error, completion, and latency
limits. For a regression, reproduce the gap between known good and bad
revisions on the same workload. Use [program-ttl-tuning](../program-ttl-tuning/SKILL.md)
for Program scheduling calibration and Progress-TTL tuning, or
[router-benchmark-ci](../router-benchmark-ci/SKILL.md) to add a persistent case.

## Choose a benchmark

- Use [Router CPU overhead](../../../docs/benchmarks/router_overhead.md) for
  routing input, policy cost, or HTTP forwarding with mock workers. Preserve
  matched direct-worker results and check whether the harness is CPU-bound.
  Report tail latencies side by side because subtracting P99s cannot isolate
  the Router's P99.
- Use the [L0](../../../docs/benchmarks/grpc_frontend_l0.md) and
  [L1](../../../docs/benchmarks/grpc_frontend_l1.md) CPU frontend harnesses to
  isolate encoding and reuse. Check observed reuse and bypasses. These harnesses
  omit HTTP ingress, policy selection, and model execution.
- Use the [gRPC/HTTP](../../../tests/python/e2e/perf/grpc/README.md) or
  [L1 encode](../../../tests/python/e2e/perf/l1_encode/README.md) E2E scenario
  for the matching real-worker path. Distinguish Router encoding reuse from
  backend KV reuse before attributing a change in client TTFT.
- Use [Router policy replay](../../../tests/python/e2e/perf/router_policy/README.md)
  for workload-level policy or placement comparisons. Match topology and replay
  load. Check requests, successes, and the actual sample count for each
  reported latency metric.

Use [router-tokenizer-cache](../router-tokenizer-cache/SKILL.md) to diagnose
encoding-cache hits or bypasses and [router-kv-aware](../router-kv-aware/SKILL.md)
to trace event-backed placement or worker prefix reuse.

## Run a comparison

1. Pin both revisions and the binaries actually served, worker and transport
   settings, model and tokenizer, hardware and CPU/GPU placement, and the
   request mix and output limits. Record startup and workload commands,
   warmup, cache state, and whether the client drives a fixed arrival rate or
   holds a fixed concurrency. Compare stacks as a whole when other material
   settings change.
2. Trace one eligible request or a steady-state window from client submission
   through Router selection, encoding or forwarding to the worker and back.
   Confirm the changed path is active with a counter or trace, including
   fallback reasons. Identify which stage could move the primary metric.
   Keep low-overhead timing runs separate from diagnostic profiles.
3. Change one factor with a prediction for the work it should remove and an
   observable outcome. Keep request and result checks in both arms. For an
   adoption decision, repeat independent baseline/candidate pairs on the same
   machine, alternating order when practical. Report paired deltas and spread.
   Treat a change within run-to-run variability as inconclusive.

## Estimate remaining headroom

For a capacity or optimization ceiling, record offered and successful request
rates, latency budget, errors, and saturation under the matching deployment.
Bound removable work using the stages that actually delay caller-visible output
and account for overlap. Label the bound as an estimate and keep it separate
from measured results. Repeat the attribution if the bottleneck moves from the
Router to the workers or connector.

## Report what the runs support

Record exact artifacts, configurations, per-run metrics and sample counts,
timeouts and failures, and the evidence that the path was exercised. Retain
failed or incomplete runs. Report what improved and whether the change meets
the original limits. If the candidate did not move the target, identify whether
it was inactive, shifted the cost, or left the question open. State the next
measurement only when it can distinguish those cases. A microbenchmark or mock
can establish work removed in the Router. Qualify deployment claims with the
matching real backend and topology, or identify which result is still missing.
