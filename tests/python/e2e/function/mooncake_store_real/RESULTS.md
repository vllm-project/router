# Recorded real Mooncake Store results

Latest serial run on 2026-12-22, using tested code
`900110cc592655694a6d132436ff4b82ec7e409c` on Router base
`18f6a9701a39322cff12322c21d08ca4c5620545`.
Subsequent documentation changes preserve the tested Python sources.

**Result: 10 passed, 0 failed, 0 skipped in 741.93 seconds.**
Container-process wall time was 745.42 seconds. The previous
output mismatch was investigated and the test's numerical precondition corrected;
see the controls below. CI placement remains deferred.

## Environment and measurement scope

- Two NVIDIA L20 GPUs, one per worker, TP=1; driver 580.196.07.
  **L4 execution, capacity and runtime remain unverified.**
- vLLM 0.34.0, Mooncake CUDA13 0.3.14, Torch 2.14.0+cu130, CUDA 13.0,
  Python 3.12.3, pytest 9.2.0.
- Full-attention Qwen3/Qwen2.5 workers use `VLLM_BATCH_INVARIANT=1`.
  Qwen3.5 uses mode 0 because the pinned `GDN_ATTN` backend rejects mode 1.
  Per-worker modes are retained in `evidence.json`; hybrid output checks are
  empirical results for these inputs and this stack.
- Native debug Router; Docker quota 8 CPUs / 24 GiB host RAM, 8 GiB shared memory.
- TCP Store transport on an isolated internal container network. Every group
  starts a private Master, real engines and a Router, using tenant `default`.
- The supplied Dockerfile built successfully. The measured run used the same
  private image derived from it after earlier engine starts, retaining generated
  compiler caches. Models were already downloaded. Each group still starts
  fresh engines and clears GPU prefix state before its probes.
- No additional compiler-cache image was prepared for the follow-up configuration;
  any initialization it triggers is included in pytest time. Build/install,
  model downloads and original cache-image preparation are excluded.
  Cold-image and L4 budgets remain unmeasured.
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
| `full-full-same` | PASS / 90.593 s | PASS / 12.483 s | 103.076 | 2626 / 2626 |
| `full-full-different` | PASS / 128.328 s | PASS / 36.707 s | 165.035 | 2626 / 2422 |
| `hybrid-full` | PASS / 139.557 s | PASS / 33.894 s | 173.451 | 3100 / 2626 |
| `hybrid-hybrid-same` | PASS / 117.467 s | PASS / 25.999 s | 143.466 | 3100 / 3100 |
| `hybrid-hybrid-different` | PASS / 124.434 s | PASS / 32.400 s | 156.834 | 3100 / 5420 |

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
| Previously failing full receiver, 2016-token incomplete input | 1984 | 1190 | 227540992 | Matches receiver baseline |

The mixed pair now completes both input classes, both isolation directions and
both own-model controls. Both same-hybrid input classes also pass actual
state-checkpoint removal: after removing all required state objects, the GPU-cold
receiver has zero Router credit, external hits and load bytes; genuine writes
rebuild restoration. Both directions of both different-model homogeneous pairs
pass isolation and own-model positive controls.

## Investigation of the previous output mismatch

The initial run at `1375feee723b396f9bccdf5cbac29ab76bc1f162` had
9 passes / 1 failure in 727.62 seconds (container 731.26 seconds). The
`hybrid-full-incomplete-block` case failed at Qwen3-0.6B's own-model
2016-token restoration control after its cross-model negative probe passed.
Expected/actual reuse was 1984 tokens and Router credit 1190; successful load
bytes were 227540992, with zero new connector failed keys/errors.
The cold output was `")--> \n "`; the restored output was `", 10"`.
That historical failed row did not reach its reverse incomplete-block probe.

The same condition was reproduced and then isolated on the same L20 stack:

| Control | Cold output | Reused-prefix output | External behavior |
| --- | --- | --- | --- |
| Direct Qwen3-0.6B, no Router; one longer cold warmup | `")--> \n "` | `")--> \n "` | GPU hit 1984; zero external hits/bytes |
| Direct Qwen3-0.6B, no Router; original Store seed sequence | `")--> \n "` | `", 10"` on all three restores | 1984 external hits / 227540992 loaded bytes each |
| One Qwen3-0.6B worker; Router **and Mooncake disabled**; incremental GPU warmups | `")--> \n "` | `", 10"` | GPU hit 1984; no Store connector exists |
| Direct worker with batch invariance enabled | `", 10"` | `", 10"` for GPU reuse and all three Store restores | Same actual restoration checks |

Cold output was repeated twice, and clearing the cache returned the same cold
output. Every request used temperature 0, seed 0 and four generated tokens.
The Mooncake-disabled control used the identical 2016 token IDs and incremental
warmup lengths 1153, 1729 and 2305, without GPU resets between those warmups.

First-token log probabilities explain the sensitivity:

| Mode | `)` | `,` | Selected token |
| --- | ---: | ---: | --- |
| Default cold computation | -4.145379066 | -4.145379066 | `)` |
| Incremental GPU reuse, Mooncake disabled | -4.178247929 | -4.115747929 | `,` |
| Default Store restoration | -4.178247929 | -4.115747929 | `,` |

The no-Store control reproduces the same changed output **and** first-token
log probabilities. A separate temporary Store audit reproduced the divergence
while verifying **142 PUT payloads and 138 GET payloads**, comparing GPU source
to stored bytes and stored bytes to GPU destination: **zero byte mismatches**.
The audit is diagnostic instrumentation, not part of the committed test runtime.

This isolates the reported symptom to shape-sensitive numerical execution and
a missing determinism precondition in the exact-output test. It does not
establish a Router or Mooncake data-corruption defect. No upstream bug issue
was filed for this symptom. vLLM documents that online reproducibility requires
[batch invariance](https://github.com/vllm-project/vllm/blob/v0.34.0/docs/usage/reproducibility.md);
a fixed seed alone does not supply that guarantee.

The test now enables invariant kernels for the supported full-attention models.
A trial enabling the mode for every model failed setup with
`VLLM batch_invariant mode is not supported for GDN_ATTN`, so Qwen3.5 explicitly
uses mode 0. The pinned [support documentation](https://github.com/vllm-project/vllm/blob/v0.34.0/docs/features/batch_invariance.md)
lists the full Qwen3/Qwen2.5 models. Hybrid exact-output checks remain empirical
checks for these fixed inputs and this stack, not a general determinism guarantee.
Prompts, cache-boundary oracles and strict output comparisons are unchanged.

## Earlier diagnostic retained separately

An earlier exact-boundary warmup experiment with Qwen3-0.6B and a different
224-token prompt also produced a Store-restored output mismatch. A paired
GPU-only control reused 192 tokens, loaded zero external bytes and matched
the cold output. The corresponding 224-token row in the initial ten-case matrix
passed with its corrected N+1 checkpoint warmups.

That earlier observation remains scoped to its own warmup/input conditions.
The current numerical investigation does not establish a shared cause or show
that earlier condition fixed. It is separate from the latest ten-case session
and its timings.

## Remaining validation

Real L4 x 2 execution/capacity, cold-image and repeated-run timing, general hybrid
output determinism and CI placement remain unverified. No `ready` mark or
pipeline command was added for these suites.
