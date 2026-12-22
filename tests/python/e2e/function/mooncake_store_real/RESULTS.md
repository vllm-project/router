# Recorded real Mooncake Store results

One serial run on 2026-12-22, using tested code
`1375feee723b396f9bccdf5cbac29ab76bc1f162` on Router base
`18f6a9701a39322cff12322c21d08ca4c5620545`.
Subsequent documentation changes preserve the tested Python sources.

**Result: 9 passed, 1 failed, 0 skipped in 727.62 seconds.**
Container-process wall time was 731.26 seconds. The one failure remains
enabled and visible; this suite is not ready for CI integration.

## Environment and measurement scope

- Two NVIDIA L20 GPUs, one per worker, TP=1; driver 580.196.07.
  **L4 execution, capacity and runtime remain unverified.**
- vLLM 0.34.0, Mooncake CUDA13 0.3.14, Torch 2.14.0+cu130, CUDA 13.0,
  Python 3.12.3, pytest 9.2.0.
- Native debug Router; Docker quota 8 CPUs / 24 GiB host RAM, 8 GiB shared memory.
- TCP Store transport on an isolated internal container network. Every group
  starts a private Master, real engines and a Router, using tenant `default`.
- The supplied Dockerfile built successfully. The measured run used a private
  image derived from it after earlier engine starts, retaining generated
  compiler caches. Models were already downloaded. Each group still starts
  fresh engines and clears GPU prefix state before its probes.
- Build/install, model downloads and preparation of the compiler-cache image
  are excluded. Cold-image and L4 budgets remain unmeasured.
- All five pairs' normalized Python source hashes match the tested commit.
  All pairs used the same Router binary SHA-256:
  `7e81dbb7f799122b95a90dfebc141637b36109d3cd2c1915ced2042b59fd72fb`.

## Each large scenario and input class

Times are JUnit-attributed seconds including setup/call/teardown. The first
variant starts the shared pair. Pytest can charge a previous parametrized
fixture's cleanup to the next pair's setup; the final fixture cleanup appears
in the final case's teardown. These rows are not isolated per-group deployment
benchmarks. Budget the complete measured session rather than just call times.

| Group | Full block | Incomplete block | Sum / s | Sampled GPU A / B peak, MiB |
| --- | --- | --- | ---: | ---: |
| `full-full-same` | PASS / 96.774 s | PASS / 11.325 s | 108.099 | 2648 / 2648 |
| `full-full-different` | PASS / 124.588 s | PASS / 34.278 s | 158.866 | 2648 / 2440 |
| `hybrid-full` | PASS / 131.852 s | FAIL / 18.235 s | 150.087 | 3100 / 2648 |
| `hybrid-hybrid-same` | PASS / 121.476 s | PASS / 26.842 s | 148.318 | 3100 / 3100 |
| `hybrid-hybrid-different` | PASS / 130.638 s | PASS / 31.503 s | 162.141 | 3100 / 5420 |

The one-second GPU samples are sampled maxima, not allocator peaks. The largest
observed sample was **5420 MiB on an L20**. It does not establish an L4 result.

The runtime-selected full-attention block/Store chunk was 64 tokens.
Qwen3.5 reported three cacheable Mamba groups and one full-attention group,
all with 576-token GPU blocks/Store chunks and a 16-token hash unit.
All required seed-object inventories completed with zero missing objects.

## Successful physical restoration examples

| Probe | Actual restored tokens | Router RAM credit | Successful load bytes | Output |
| --- | ---: | ---: | ---: | --- |
| Full/full same model, 192-token full input | 128 | 76 | 14680064 | Matches receiver baseline |
| Its 193-token control | 192 | 115 | 22020096 | Matches receiver baseline |
| Hybrid receiver in hybrid/full, 1728-token full input | 1152 | 691 | 33693696 | Matches receiver baseline |

Both same-hybrid input classes also passed actual state-checkpoint removal:
after removing all required state objects, the GPU-cold receiver had zero
Router credit, external hits and load bytes; genuine writes rebuilt restoration.
Both directions of the different-hybrid pair passed isolation and own-model
positive controls. Different-full checkpoints passed both input classes.

## Open output-consistency failure

`hybrid-full-incomplete-block` failed at the full model's own-model positive
control. A is Qwen3.5-0.8B; B is Qwen3-0.6B. The preceding A-only negative
probe on B passed with zero cross-model credit and external reuse.

For B's own 2016-token prompt:

| Observation | Value |
| --- | --- |
| Inventory-derived expected restore | 1984 tokens |
| Actual response cached tokens / external-hit delta | 1984 / 1984 |
| Expected / actual Router credit | 1190 / 1190 |
| Successful `load_get` bytes | 227540992 |
| New connector failed keys / errors | 0 / 0 |
| Cold baseline output, JSON-escaped | `")--> \n "` |
| Restored output | `", 10"` |

The output comparison fails despite matching routing/transfer counters.
The cause is **unresolved**; this evidence does not identify a Router defect,
connector corruption or numerical variance as the cause.

The failed case stops before its reverse full-to-hybrid incomplete-block
probe and own-hybrid control. Its duration measures that failed path.
The full-block variant did complete both directions and both controls.
Retain the strict assertion and investigate before CI placement or a
backend-support claim; a healthy complete-case budget needs a rerun.

Use the pinned image/models and the README command with `-k hybrid-full`
to focus on this pair. Artifacts preserve the exact token IDs, request ID,
expected/actual credit, baseline/output, before/after counters, native object
inventories and Router/worker/Master logs.

## Earlier diagnostic retained separately

An earlier exact-boundary warmup experiment with Qwen3-0.6B and a different
224-token prompt also produced a Store-restored output mismatch. A paired
GPU-only control reused 192 tokens, loaded zero external bytes and matched
the cold output. The corresponding 224-token row in the final matrix passes
with its corrected N+1 checkpoint warmups.

That earlier observation remains scoped to its own warmup/input conditions.
It does not establish a shared cause or show the earlier condition fixed.
It is separate from the ten-case session and its timings.

## Remaining validation

Real L4 x 2 execution, the selected-stack output discrepancy, complete
execution after that failure, cold-image/repeated-run timing and CI placement
remain open. No `ready` mark or pipeline command was added for these suites.
