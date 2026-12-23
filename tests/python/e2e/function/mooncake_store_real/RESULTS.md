# Recorded real Mooncake Store smoke results

Latest vLLM **0.30.0** run on 2026-12-23, tested Python code
`ca4b7b7cfa95903b369a53c57d2c66391598a067`, based on Router
`18f6a9701a39322cff12322c21d08ca4c5620545`.
Subsequent documentation changes preserve the tested Python sources.

**2 passed, 0 failed, 0 skipped in 203.90 seconds.**
Container-process wall time was **207.83 seconds**.

## Current retained cases

| Case | Result | JUnit-attributed seconds | Sampled GPU A / B peak, MiB |
| --- | --- | ---: | ---: |
| `full-full-same-full-block` | PASS | 96.996 | 2615 / 2615 |
| `hybrid-hybrid-same-incomplete-block` | PASS | 106.860 | 3281 / 3285 |

Each row includes its pair's setup, call and teardown. Session/framework overhead
accounts for the small difference between row sums and the pytest session.
The full case verifies cross-worker restore, final-token recomputation and a
longer positive control. The hybrid case verifies incomplete-block restore,
actual state-checkpoint removal, zero reuse and genuine-write recovery.

All **five physical probes** passed exact output, Router credit, cached-token,
external-hit/read-byte and connector-error assertions. Seed inventories were
complete. Actual full-attention U=16: input 48 restores 32 tokens (credit 19),
and input 49 restores 48 (credit 28). Actual hybrid U=544: input 1904 restores
1632 tokens (credit 979), then 0 after state removal, then 1632 after rebuild.
Hybrid positive output matches the independent local-GPU checkpoint reference;
its zero-reuse output matches the cold reference. It does not claim hybrid
all-cold/restore bitwise equivalence.

## Environment and limits

- Independent two-NVIDIA-L20 debug machine, one GPU per worker, TP=1;
  driver 580.196.07. **L4 execution, capacity and runtime remain unverified.**
- vLLM 0.30.0, Mooncake CUDA13 0.3.14, Torch 2.13.0+cu130, CUDA 13.0,
  Python 3.12.16, pytest 9.2.0; native debug Router.
- The test image uses the repository's existing CI 0.30 image as its base,
  adds SDK/system/test dependencies and reinstalls the current Router plugin.
  The Dockerfile recipe is at `4e2bf8438aee6510f600299d66c98e0bdde635ae`;
  both build and runtime assertions require vLLM 0.30.0. No CI upgrade.
- GPU quota: 8 CPUs / 24 GiB RAM / 8 GiB shared memory. The separate
  4-CPU / 4-GiB mock run passed all 65 cases in 285.32 s (process 287.82 s).
  Adding session times is not a measured combined-job wall time.
- Operator-configured Store bindings use actual native worker metadata from
  the read-only worker extension. Automatic Store discovery is not claimed for
  0.30; routing/discovery rules remain covered by CPU mocks.
- Qwen3-0.6B uses invariant mode 1; Qwen3.5-0.8B uses mode 0 because the pinned
  GDN_ATTN backend rejects mode 1. Evidence records each mode and both hybrid
  numerical references with actual local-hit/zero-external-read assertions.
- Private real Master per case, tenant `default`, TCP on an internal Docker
  network. Only test-owned data and processes are cleaned.
- Models were already downloaded. The final run reuses compiler caches from
  the initial 0.30 attempt; initialization is included, build/install/download
  and cache-image preparation are excluded. This is a single shared-host,
  warm-compiler-cache observation, not a cold-image or repeated CI budget.
- All **16 source fingerprint comparisons** match the tested code: four mock
  files and six real files in each pair. Common Router binary SHA-256:
  `7e81dbb7f799122b95a90dfebc141637b36109d3cd2c1915ced2042b59fd72fb`.
- Largest one-second sampled GPU use: **3285 MiB on L20**, not an allocator
  peak. It does not establish L4 capacity.

## vLLM 0.30 numerical-oracle diagnosis

The first strict 0.30 run had **1 pass / 1 failure in 587.36 s**, including
first-use FlashInfer/Triton compilation. The full case passed. The hybrid
restore had the expected 1632 cached/external tokens, credit 979, 40,108,032
successful read bytes, complete seed objects and zero connector errors, but
its text `ploration)\t` differed from cold text `tracting)\t`.
The state-deletion/rebuild phases had not yet run in that attempt.

A separate native vLLM 0.30 control disabled both Router and Mooncake. For
identical token IDs, two cold 1904-token executions returned `tracting)\t` with
zero cached tokens. GPU-only inputs 1089 then 1633 then 1904 had actual local
cached counts 0, 1088 and 1632; the last returned `ploration)\t`, exactly the
initial Store-restored text. Different GDN execution shapes therefore explain
this symptom without establishing a Router/Store payload defect.

The final oracle preserves the original prompt, lengths, exact text assertions
and physical counters. B independently establishes the equivalent local-GPU
2U -> 3U checkpoint execution, requiring zero external-hit/read-byte deltas.
Positive Store probes compare against that reference; the zero-reuse probe
compares against cold execution. No expected-failure marker, skip, output
tolerance or prompt replacement was introduced. No upstream bug issue was filed
for this explained symptom. This is not a general hybrid determinism guarantee.

Earlier image bring-up also exposed missing msgpack/native RDMA libraries;
those setup failures are addressed by the test dependency recipe and are not
counted as functional passes.

## Historical vLLM 0.34 results

The previous reduced selection passed in **214.43 s** at
`53da801c6bc7b9173299b73dbc409164a1c8a7d2` on vLLM 0.34.0 /
Torch 2.14.0+cu130. The earlier five-pair/ten-case suite passed in **741.93 s** at
`873eb689b5bba82f54a697fb479ebca4723b4b65`.
These are historical scope measurements, not 0.30 compatibility evidence or a
controlled performance comparison with the current run.

The historical 2016-token full-model mismatch also reproduced without Store.
A separate historical audit matched 142 PUT and 138 GET payloads byte for byte;
those payload-audit counts do not describe the current 0.30 run. See the
[historical report](https://github.com/zhumingjue138/router/blob/873eb689b5bba82f54a697fb479ebca4723b4b65/tests/python/e2e/function/mooncake_store_real/RESULTS.md)
for its controls and the separately scoped 224-token experiment. No diagnosis
or fix is claimed for that separate experiment.

L4 validation, cold/repeated budgets, general hybrid determinism and CI placement
remain open. Different-real-model interoperability and the exact pool
lookup-to-commit interleaving are outside the retained smoke scope.
No ready mark or pipeline command was added.
