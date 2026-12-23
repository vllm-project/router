# Real Mooncake Store smoke checks: two GPUs, two cases

This suite starts one real Mooncake Master, two vLLM HTTP engines and one
native Router per case. Worker A uses the first allocated GPU; B uses the
second. Each worker has TP=1. The two cases run serially with fresh processes
and a private Master for each pair.

The resource target is **L4 x 2**, marked `L4,cuda,gpu,cards_2`.
Selecting these tests requires two available CUDA GPUs and the pinned stack;
missing prerequisites fail setup. There is no mock fallback or silent GPU skip.
CI wiring and the `ready` mark remain deferred until runtime is reviewed.

## Two retained physical checks

| Case / pytest ID | A and B | Checks |
| --- | --- | --- |
| `full-full-same-full-block` | Qwen3-0.6B on separate GPUs | A writes real KV; GPU-cold B restores it. The full-block request recomputes its final token; a 3U+1 positive control proves the last whole block exists and is usable. |
| `hybrid-hybrid-same-incomplete-block` | Qwen3.5-0.8B on separate GPUs | B restores real attention and state for an incomplete-block input. Removing all state checkpoints gives zero reuse; genuine engine writes rebuild restoration. |

These are **two collected cases**, not a pair/length cross product. The model
download helper requires only these two pinned checkpoints. Receiver B has its
own clean output baseline. Full/full different models, hybrid/full and
hybrid/hybrid different models are removed from the real suite.

Router namespace isolation, reported cache-group boundaries, checkpoint
requirements, and full/incomplete request boundaries remain in the CPU
[65-case mock suite](../mooncake_store/README.md). Its full/hybrid namespace
negative checks deliberately share token hashes and verify that another model's
attention or state cannot complete the receiver's prefix. These routing checks
do not establish physical compatibility of different real models.

Let U be the least common multiple of the reported hash units, cacheable GPU
block sizes and Store chunk sizes across the pair. The full-attention input has
3U tokens; the hybrid input has 3U + U/2 tokens. Seed genuine prefixes of
2U/3U/4U, each with one trailing input token to export the target checkpoint.
The independent native object inventory derives complete restorable prefixes,
requiring attention chunks and an exact state checkpoint when applicable,
capped before the final input token. RAM credit is floor(restored tokens x 0.6).

Example with full-attention U=64: a 192-token input restores 128 tokens and earns
76 credit; its 193-token control restores 192 and earns 115. Hybrid restore
boundaries come from the actual reported layout, not a fixed 16-token assumption.

## Assertions and synchronization

- Read actual `/kv_routing_capabilities` reports for GPU layout and hashing.
  A read-only worker extension queries the native vLLM 0.30 connector through
  the dev-only `/collective_rpc` endpoint for Store chunk sizes and object
  prefixes. Assert group IDs, partial-hash behavior, Master/tenant identity and
  identical prefixes for the matching workers. Write these actual values to
  `operator-layout.json` and pass `--kv-hybrid-layout` to Router. This exercises
  the documented operator-configured Store binding, not automatic Store
  discovery, which requires a newer engine. The extension never changes KV data.
- Establish a cold output baseline for receiver B using fixed token IDs for
  its own model. Hybrid also computes an independent local-GPU checkpoint
  baseline: warm 2U+1 then 3U+1 input tokens and submit the target input without
  resetting the GPU between them. Assert actual local cached tokens of
  0/2U/3U and zero external-hit/load-byte deltas. Compare Store restoration
  exactly with this equivalent checkpoint execution; compare zero restoration
  with the cold baseline. Full attention uses its invariant cold baseline.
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
- In the same-hybrid group, remove all observed state-checkpoint objects
  through the real Store SDK. Wait for native removals and Router coverage,
  then check zero restoration before rebuilding through genuine engine writes.

The Master uses the `default` tenant. Each group owns a separate Master and
data pool, so its Store cleanup cannot erase another group's data. A named
tenant alone is insufficient isolation when Master multi-tenancy is disabled.
Only test-owned subprocesses are terminated.

## Exact-output comparison and numerical behavior

The full-attention Qwen3 workers explicitly use
`VLLM_BATCH_INVARIANT=1`. Cold prefills and prefix-restored prefills use different
compute shapes; `temperature=0` and a fixed seed alone do not make their
floating-point kernels reproducible. See the pinned vLLM 0.30.0
[reproducibility documentation](https://github.com/vllm-project/vllm/blob/v0.30.0/docs/usage/reproducibility.md)
and [batch-invariance support](https://github.com/vllm-project/vllm/blob/v0.30.0/docs/features/batch_invariance.md).

Qwen3.5 uses `VLLM_BATCH_INVARIANT=0` because the pinned `GDN_ATTN` backend
explicitly rejects invariant mode. Cold and checkpoint-based GDN computations
have different floating-point shapes, so a single all-cold output is not an
exact numerical oracle for a restored suffix. Hybrid positive probes use the
validated local-GPU checkpoint reference described above; zero-reuse probes
use the cold reference. Every probe retains exact text equality, and both
references and their actual hit/read counters are recorded in `evidence.json`.
This is empirical fixed-input/stack evidence, not a general hybrid determinism
guarantee. Each worker's selected mode is retained too.

A separate vLLM 0.30 control disabled both Router and Mooncake. For the same
1904-token input it reproduced cold output `tracting)\t` twice, while genuine
GPU-only incremental reuse of 1632 tokens produced `ploration)\t`, exactly the
initial Store-restored output. This establishes a numerical-oracle mismatch
for that symptom rather than identifying a Router/Store payload defect. The
checkpoint reference preserves the original tokens, lengths and restore counts.

In the historical 0.34 investigation, the 2016-token mismatch reproduced with
Mooncake completely disabled:
GPU-only incremental prefix reuse produced the same changed output and first-token
log probabilities. A separate real Store audit compared 142 PUT and 138 GET
payloads byte for byte with zero mismatches. Enabling invariant kernels for the
full model made cold/GPU/three Store restores agree. See [RESULTS.md](RESULTS.md)
for the historical controls and scope; those results do not establish 0.30
compatibility. Current results use the explicit 0.30 numerical references
above; requests and cache-boundary expectations are unchanged.

## Pinned stack and models

Use the separate [Dockerfile](Dockerfile): vLLM **0.30.0** and
`mooncake-transfer-engine-cuda13==0.3.14`, with the Router worker-layout plugin.
The default base and runtime assertion both pin 0.30.0, matching the existing
CI version. The image adds the Store SDK, its native system libraries and test
dependencies; it does not upgrade vLLM. The plugin is reinstalled from this
checkout, even when the base image already contains a Router package.
`VLLM_IMAGE` can select an existing CI image, and `PIP_INDEX_URL` can select a
package mirror; the final version assertion still requires vLLM 0.30.0.
The native Router binary is mounted separately.

[prepare_models.py](prepare_models.py) pins both Hugging Face revisions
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
batch budget 4096 to accommodate their runtime-selected attention blocks;
full workers use 512. Exact group/block sizes are recorded in `evidence.json`.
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

See [RESULTS.md](RESULTS.md) for the reduced suite's measured result and the
historical ten-case comparison. L4 execution and CI placement remain unverified.


Pytest artifacts retain Router, worker and Master logs, reported layouts,
checkpoint revisions, stack versions, binary/source hashes and per-probe
metric deltas in `evidence.json`.
`gpu-memory.json` contains one-second nvidia-smi samples, including the GPU
names; its maximum is a sampled peak, not an allocator peak. JUnit and
`--durations=0` retain setup, call and teardown costs. Each retained case includes its pair's startup. Cleanup of the first pair can
be charged to the next case's setup; final cleanup appears in the last teardown.

See [RESULTS.md](RESULTS.md) for actual execution results and remaining gaps.
Collection or successful model startup does not establish real KV restoration.
