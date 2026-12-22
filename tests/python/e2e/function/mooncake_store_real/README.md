# Real Mooncake Store acceptance: two GPUs, five model pairs

This suite starts one real Mooncake Master, two vLLM HTTP engines and one
native Router. Worker A uses the first allocated GPU; B uses the second.
Each worker has TP=1. All five groups run serially, with fresh processes and
a private Master per group. The two request-length variants reuse that pair.

The resource target is **L4 x 2**, marked `L4,cuda,gpu,cards_2`.
Selecting these tests requires two available CUDA GPUs and the pinned stack;
missing prerequisites fail setup. There is no mock fallback or silent GPU skip.
CI wiring and the `ready` mark remain deferred until runtime is reviewed.

## Large and small scenarios

| Group / pytest parameter | A | B | Checks in each length variant |
| --- | --- | --- | --- |
| `full-full-same` | Qwen3-0.6B | Qwen3-0.6B | A writes real KV; GPU-cold B restores it. |
| `full-full-different` | Qwen3-0.6B | Qwen2.5-0.5B-Instruct | A-to-B and B-to-A isolation; each receiver then restores its own objects. |
| `hybrid-full` | Qwen3.5-0.8B | Qwen3-0.6B | Hybrid-to-full and full-to-hybrid isolation, each with an own-model positive control. |
| `hybrid-hybrid-same` | Qwen3.5-0.8B | Qwen3.5-0.8B | Cross-worker restoration, loss of all required real state checkpoints, zero reuse, then restoration rebuilt by real writes. |
| `hybrid-hybrid-different` | Qwen3.5-0.8B | Qwen3.5-2B | Both isolation directions and own-model positive controls. |

Each group has `full-block` and `incomplete-block`: **10 collected cases**.
Let U be the least common multiple of the reported hash units, cacheable GPU
block sizes and Store chunk sizes across the pair. Full input has 3U tokens;
incomplete input has 3U + U/2 tokens. Seed genuine prefixes of 2U, 3U and 4U, preserving earlier hybrid checkpoints.
Each warmup request has one additional input token so the engine can export
state at the intended boundary before final-token recomputation.
Expected reuse is computed independently from the complete native object
inventory: all required attention chunks and an exact checkpoint must exist,
at an alignment permitted by the actual layout, capped before the final input
token. Hybrid layouts may restore at an interior checkpoint when partial hits
are supported. RAM credit is floor(restored tokens x 0.6).

A GPU-cold 3U+1 control in every full-block variant must restore 3U, proving
the final whole block exists and is usable. A missing final-token cap cannot
hide behind absent Store data.
No fixed 16-token assumption is made for full attention.

Example for full attention: if U=64, a 192-token full-block probe restores only 128 tokens despite longer stored data
and earns 76 Router credit. A 224-token incomplete-block probe restores the
seeded 192 tokens and earns 115. For different checkpoints, the same token IDs
give the other model zero Store credit and zero external cached tokens.

## Assertions and synchronization

- Read actual `/kv_routing_capabilities` reports. Assert the full/hybrid layout,
  Master/tenant identity and compatible/distinct object prefixes. Different
  models use different real checkpoint files, never just different aliases.
- Establish a clean output baseline for each receiver using identical explicit
  token IDs valid for all four vocabularies. Compare only with that model.
- Wait for successful GPU-only `/reset_prefix_cache?reset_external=false`.
  A one-token sentinel advances the scheduler to publish its queued native
  `AllBlocksCleared` event without creating a complete cache block.
  Wait for the Router to apply that exact worker sequence.
- Compute the complete required object inventory with the installed engine's
  hash helper, reported root/hash units, Store chunk sizes and real prefixes.
  Wait for every attention object and the exact final state checkpoints in
  native Master events and in the actual Store API. Wait for
  a later native SDK control PUT/REMOVE outside all model namespaces, then
  the Router's public chunk coverage to match the complete inventory. No fabricated
  KV data or injected events are used.
- Temporarily remove the other worker from routing candidates for the probe;
  the receiver remains bound to its Store. Check exact Router weighted credit,
  response cached tokens, engine external-hit deltas, successful connector
  `load_get` bytes, zero connector errors and baseline output.
- Negative model pairs also restore the receiver's own data, so a broken or
  disabled connector cannot pass as successful isolation.
- In the same-hybrid group, remove all observed state-checkpoint objects
  through the real Store SDK. Wait for native removals and Router coverage,
  then check zero restoration before rebuilding through genuine engine writes.

The Master uses the `default` tenant. Each group owns a separate Master and
data pool, so its Store cleanup cannot erase another group's data. A named
tenant alone is insufficient isolation when Master multi-tenancy is disabled.
Only test-owned subprocesses are terminated.

## Exact-output comparison and numerical behavior

The full-attention Qwen3/Qwen2.5 workers explicitly use
`VLLM_BATCH_INVARIANT=1`. Cold prefills and prefix-restored prefills use different
compute shapes; `temperature=0` and a fixed seed alone do not make their
floating-point kernels reproducible. See the pinned vLLM 0.34.0
[reproducibility documentation](https://github.com/vllm-project/vllm/blob/v0.34.0/docs/usage/reproducibility.md)
and [batch-invariance support](https://github.com/vllm-project/vllm/blob/v0.34.0/docs/features/batch_invariance.md).

Qwen3.5 uses `VLLM_BATCH_INVARIANT=0` because the pinned `GDN_ATTN` backend
explicitly rejects invariant mode. Its exact-output assertions remain enabled;
passing these fixed inputs is empirical evidence for this stack, not a general
hybrid determinism guarantee. Each worker's selected mode is retained in
`evidence.json`. These modes also affect the measured runtime.

The previous 2016-token mismatch reproduced with Mooncake completely disabled:
GPU-only incremental prefix reuse produced the same changed output and first-token
log probabilities. A separate real Store audit compared 142 PUT and 138 GET
payloads byte for byte with zero mismatches. Enabling invariant kernels for the
full model made cold/GPU/three Store restores agree. See [RESULTS.md](RESULTS.md)
for the controls and scope. No output assertion, request, or cache-boundary
expectation was weakened.

## Pinned stack and models

Use the separate [Dockerfile](Dockerfile): vLLM **0.34.0** and
`mooncake-transfer-engine-cuda13==0.3.14`, with the Router worker-layout plugin.
This image leaves the repository's existing CI worker image unchanged.
The native Router binary is mounted separately.

[prepare_models.py](prepare_models.py) pins all four Hugging Face revisions
and writes their absolute snapshot paths/revisions into a manifest. Workers
serve those exact local checkpoint paths, including in their model names,
so native server-info and layout identities agree. No alias-only model
isolation is used.
Prepare models with network access; the GPU run can use an internal Docker
network with no external egress. The TCP Store transport requires a real LAN
interface; loopback-only `--network none` is insufficient.
Override `MOONCAKE_REAL_LOCAL_IP` only when hostname resolution does not select
the intended private interface.

Workers use eager execution, context 4096 and one sequence. Hybrid workers use
batch budget 4096 to accommodate their runtime-selected attention blocks
(the inspected Qwen3.5-0.8B stack selects 576 tokens); full workers use 512.
The context bound includes the actual 4U prefix, trailing input and output length.
Each worker has 1 GiB explicit GPU
KV cache and 1 GiB embedded CPU Store segment each. These bounds target L4
capacity; actual L4 memory use still needs an L4 run.

## Reproduce

Run these commands from the repository root on Linux with two allocated GPUs.
The GPU indices below must refer to that job's allocated devices.

```bash
cargo build --locked --bin vllm-router
docker build -f tests/python/e2e/function/mooncake_store_real/Dockerfile \
  -t router-mooncake-real:local .
mkdir -p .artifacts/mooncake-real

docker run --rm \
  -v "$PWD:/work:ro" -v "$PWD/.artifacts/mooncake-real:/artifacts" \
  -w /work router-mooncake-real:local \
  tests/python/e2e/function/mooncake_store_real/prepare_models.py \
  --cache /artifacts/models --manifest /artifacts/model-manifest.json

docker network create --internal router-mooncake-real-job
docker run --rm --gpus '"device=0,1"' --cpus 8 --memory 24g --shm-size 8g \
  --network router-mooncake-real-job \
  -v "$PWD:/work:ro" -v "$PWD/.artifacts/mooncake-real:/artifacts" \
  -e ROUTER_BIN=/work/target/debug/vllm-router \
  -e MOONCAKE_REAL_MODEL_MANIFEST=/artifacts/model-manifest.json \
  -w /work router-mooncake-real:local -m pytest \
  --confcutdir=tests/python/e2e/function/mooncake_store_real \
  tests/python/e2e/function/mooncake_store_real -vv --durations=0 \
  --basetemp=/artifacts/pytest --junitxml=/artifacts/junit.xml
docker network rm router-mooncake-real-job
```

Use a unique network/artifact directory per concurrent job. Build/install and
model downloads are outside measured pytest time. Run serially; do not use
pytest-xdist on the same two GPUs. `-k full-full-same` selects the smallest pair.
CPU hosts can use `--collect-only` with the same isolated confcutdir.

## Evidence

The latest L20 run is **10 passed / 0 failed in 741.93 seconds**. The original
output mismatch was isolated to a missing numerical precondition in the test.
See RESULTS for the controls, corrected configuration and refreshed timings.
L4 execution and CI placement remain unverified.


Pytest artifacts retain Router, worker and Master logs, reported layouts,
checkpoint revisions, stack versions, binary/source hashes and per-probe
metric deltas in `evidence.json`.
`gpu-memory.json` contains one-second nvidia-smi samples, including the GPU
names; its maximum is a sampled peak, not an allocator peak. JUnit and
`--durations=0` retain setup, call and teardown costs. Fixture startup is
charged to the first variant. Cleanup of a parametrized pair may be charged to
the next pair's setup; final cleanup appears in the last case's teardown.

See [RESULTS.md](RESULTS.md) for actual execution results and remaining gaps.
Collection or successful model startup does not establish real KV restoration.
