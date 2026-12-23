# Recorded real Mooncake Store smoke results

Latest reduced-suite run on 2026-12-23, tested code `53da801c6bc7b9173299b73dbc409164a1c8a7d2`,
based on Router `18f6a9701a39322cff12322c21d08ca4c5620545`.
Subsequent documentation changes preserve the tested Python sources.

**2 passed, 0 failed, 0 skipped in 214.43 seconds.**
Container-process wall time was 217.75 seconds.

## Current retained cases

| Case | Result | JUnit-attributed seconds | Sampled GPU A / B peak, MiB |
| --- | --- | ---: | ---: |
| `full-full-same-full-block` | PASS | 108.458 | 2626 / 2626 |
| `hybrid-hybrid-same-incomplete-block` | PASS | 105.920 | 3096 / 3100 |

Each row includes its pair's setup, call and teardown. Session/framework overhead
accounts for the small difference between row sums and the pytest session.
The full case verifies actual cross-worker restore, final-token recomputation
and a longer positive control. The hybrid case verifies incomplete-block
restore, actual state-checkpoint removal, zero reuse and genuine-write recovery.
All **five physical probes** passed output, Router credit, cached tokens,
external-hit/byte and connector-error assertions. Seed inventories were complete.

## Environment and limits

- Two NVIDIA L20 GPUs, one per worker, TP=1; driver 580.196.07.
  **L4 execution, capacity and runtime remain unverified.**
- vLLM 0.34.0, Mooncake CUDA13 0.3.14, Torch 2.14.0+cu130, CUDA 13.0,
  Python 3.12.3, pytest 9.2.0; native debug Router.
- GPU container quota: 8 CPUs / 24 GiB RAM / 8 GiB shared memory. The independent
  4-CPU / 4-GiB mock job ran concurrently on the shared host.
- Qwen3-0.6B uses invariant mode 1; Qwen3.5-0.8B uses mode 0 because the pinned
  GDN_ATTN backend rejects mode 1. Evidence records each worker's mode.
  Hybrid output equality is empirical for the fixed inputs/stack.
- Private real Master per case, tenant `default`, TCP transport on the internal
  Docker network. Only test-owned data and processes are cleaned.
- Same previously prepared image and downloaded models as the historical run;
  inherited compiler caches remain. Build/install/download and original cache
  image preparation are excluded; current engine initialization is included.
  These shared-host single observations are not cold-image or repeated budgets.
- All ten real Python source fingerprints match the tested commit. Common Router
  binary SHA-256:
  `7e81dbb7f799122b95a90dfebc141637b36109d3cd2c1915ced2042b59fd72fb`.
- Sampled GPU maxima are one-second samples, not allocator peaks. Largest sample:
  **3100 MiB on an L20**; it does not establish L4 capacity.

## Reduction from the historical matrix

The earlier five-pair/ten-case suite passed in **741.93 seconds** at
`873eb689b5bba82f54a697fb479ebca4723b4b65`.
The current selection is two cases, measured at **214.43 seconds**, about
**71.1% less pytest time**, achieved by reducing physical scope and model starts.
This is a scope/runtime comparison between single shared-host observations,
not an inference-performance benchmark.

The current download helper needs two checkpoints instead of four.
Different-model and heterogeneous real-model integration are outside this smoke
scope. The **65 CPU mocks** retain routing-rule checks, including full/hybrid
same-hash namespace negatives. They do not prove physical compatibility of
different actual weights or tensor layouts.

## Historical numerical diagnosis

The earlier initial 9-pass/1-failure run had a 2016-token Qwen3-0.6B output mismatch.
A single worker with Router and Mooncake disabled reproduced the same output
and first-token log probabilities after incremental GPU prefix warmups.
A separate audit matched 142 PUT and 138 GET payloads byte for byte.
Invariant full-model controls made cold/GPU/Store output agree, supporting a
missing deterministic-test precondition rather than a confirmed Router/Mooncake
defect. The strict output assertion remains.

The [historical report](https://github.com/zhumingjue138/router/blob/873eb689b5bba82f54a697fb479ebca4723b4b65/tests/python/e2e/function/mooncake_store_real/RESULTS.md)
retains those controls and the separately scoped earlier 224-token experiment;
no diagnosis or fix is claimed for that separate experiment.
No upstream bug issue was filed for the explained 2016-token symptom.

L4 validation, cold/repeated timing, general hybrid determinism and CI placement
remain open. No ready mark or pipeline command was added.
