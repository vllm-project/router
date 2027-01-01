# Hybrid KV-aware acceptance

Use vLLM **0.36.0**, a router binary built from the revision under test, and
the checkpoint named by each case in `cases/hybrid_model/`. Each case's
`local_model_env` can point to an existing local checkpoint.

Run one local scenario with its exact pytest ID, for example:

```bash
export ROUTER_BIN=/path/to/vllm-router
python -m pytest -q -s -p no:cacheprovider \
  --confcutdir=tests/python/e2e/function/kv_aware \
  'tests/python/e2e/function/kv_aware/test_kv_aware_hybrid_prefix_cache.py::test_kv_aware_hybrid_prefix_reuse[qwen3_5_4b-http]'
```

GPU requirements are `worker_count * tensor_parallel_size`. Insufficient GPUs
fail the selected test. The fixture records actual worker group sizes, starts
the router with that layout, and checks Router credit against worker reuse.
Explicit `prefix_blocks` also checks the expected token count after rounding
to the declared match unit and applying any MTP tail drop.

Hybrid Merge cases use one worker to check cache accounting. P/D cases use
two workers, one for Prefill and one for Decode. Their JSON files are separate;
`case_id` preserves the original pytest IDs for the P/D configurations. The CPU
hybrid mocks cover selection of the worker holding the cached prefix.

The former Qwen3-0.6B dual-worker acceptance case and its CUDA ready/ROCm
nightly jobs are retired. CPU integration mocks cover cache-holder routing,
gRPC, streaming and overlapping requests; the hybrid cases validate real
worker cache accounting. The scheduled ROCm smoke covers a single worker.
Multi-worker placement remains untested by that lane.

The ready GPU lane uses one `h100_1` job to run `qwen3_5_4b-http` and
`deepseek_v4_tiny-http` sequentially, both in Merge mode. Each case uses one
TP=1 worker and carries `ready`, `H100`, `cuda`, `gpu` and `cards_1` marks.
The function-scoped fixture cleans up each model's workers and router before
the next case starts. The other 37 scenarios carry `H20`, `cuda`, `gpu` and
`cards_N`, where N is the total GPU count across workers; they remain manual
acceptance cases.

Select the two ready cases by hardware and CI level:

```bash
python -m pytest -q -s -p no:cacheprovider \
  --confcutdir=tests/python/e2e/function/kv_aware \
  --require-gpu-platform=cuda \
  -m 'ready and H100 and cuda and cards_1' \
  tests/python/e2e/function/kv_aware/test_kv_aware_hybrid_prefix_cache.py
```

For manual acceptance, use e.g. `-m 'H20 and cards_8'` together with `-k`
to narrow the model or protocol. The hardware marks select scenarios; they do
not detect the GPU SKU or change model parameters. The ready job targets one
H100, while the recorded GPU passes used H20-3e hardware. Validation on the
H100 ready agents, including the router CI image, checkpoint download/cache
and the combined 60-minute job budget, remains pending.

The Flash Next FP8 Merge case uses TP=2, an explicit 8 GiB KV cache budget
per GPU, and `max_num_seqs=8`. The concurrency limit keeps Mamba cache-block
demand within that budget. Its serial cache probes do not need vLLM's much
larger automatic cache allocation. GPU allocations should still be checked
for existing processes before running; a Slurm allocation does not remove them.

## DeepSeek V4 tiny on one Hopper GPU

The tiny case uses `inference-optimization/DeepSeek-V4-2.7B-tiny`, pinned to
revision `ae76ff0eb13a6fefcb93daf1210c96c8ec3c634d`. It runs HTTP Merge with
one worker and TP=1, using the checkpoint's real BF16 weights. Use H100/H20
or another GPU supported by the vLLM 0.36 V4 backend.

The checkpoint uses Transformers parameter names. The test-only
`DeepseekV4TinyForCausalLM` subclass translates those names before delegating
to the native vLLM loader; tensors, inference, attention kernels and cache
management stay native. The case's separate `hf_config_path` metadata supplies
native compression ratios, the hash-MoE layer count and the BF16 expert
declaration from the checkpoint's architecture. It normalizes the MLP type
names for Transformers validation and enables `use_cache` for this test.
The original checkpoint and Hugging Face cache files are retained unchanged.

Set `KV_AWARE_HYBRID_DEEPSEEK_V4_TINY_MODEL` to an existing snapshot if needed,
then run from the repository root:

```bash
CUDA_VISIBLE_DEVICES=0 python -m pytest -q -s -p no:cacheprovider \
  --confcutdir=tests/python/e2e/function/kv_aware \
  'tests/python/e2e/function/kv_aware/test_kv_aware_hybrid_prefix_cache.py::test_kv_aware_hybrid_prefix_reuse[deepseek_v4_tiny-http]'
```

The case validates Router/worker reuse and the expected warm, shorter-prefix
and cold counts. The model's generated text is not an accuracy benchmark.
vLLM groups the 128x and 4x compressed caches together; the Router declaration
uses the coarser 128-token state alignment. Fractional-block input is checked
against this layout's whole-block reuse boundary.

Validated on 2026-11-30 with vLLM 0.30.0 and one H20-3e: the canonical HTTP
case passed with Router/worker counts of 768/768 warm, 512/512 shorter-prefix
and 0/0 cold. The effective group block sizes were `[64, 64, 64, 256, 8, 4]`.
The 3.5-block shared prefix contained 896 tokens; its expected reusable
whole-block prefix was 768 tokens. H100 hardware validation is pending.

## Port lease directory

Worker and router ports are reserved with file locks while the test stack is
running, including during model loading before the listeners bind. Set an
absolute path to configure the directory:

```bash
export KV_AWARE_PORT_LEASE_DIR=/path/to/shared/port-leases
```

The default is `<system temporary directory>/vllm-router-e2e-ports`. Missing
directories are created. All cooperating jobs on the same GPU host must use
the same directory; separate directories cannot coordinate port reservations.
The job's user needs write access to both the directory and existing lease
files. For a shared Unix group, provision group-writable directories/files
and use `umask 0002` in the cooperating jobs so new lease files stay writable
by that group. Permissions are managed by the host owner.

An inaccessible directory or lease file fails with its path and the
`KV_AWARE_PORT_LEASE_DIR` setting in the error message. Locks are released
when the test exits, including process crashes; the small `.lock` files
remain for reuse. Logs and generated cache layouts use pytest's temporary
directory independently of this setting.

## NVFP4 P/D on two eight-GPU nodes

`deepseek_v4_pro_nvfp4-pd.json` uses **TP=8 for each of Prefill and Decode**,
requiring 16 GPUs in total. The canonical pytest fixture can launch them
concurrently on two Slurm nodes using Pyxis. The model must be supported by
the GPUs and runtime in the allocation.

Both Slurm workers must use **vLLM 0.36.0**, matching the NVIDIA CI image.
The controller checks the version reported by each worker before running the test.

The controller needs Python 3.8+, pytest, requests, and psutil>=6.0. Each worker
container needs the repository's test dependencies, NIXL, and the
appropriate HTTP/gRPC launcher. This is the same test module and assertions
as the local path, including expected reuse, NIXL activity, and error counters.

Set the following to paths available at **the same absolute location** on the
controller and both workers:

```bash
export ROUTER_SOURCE=/shared/router
export ROUTER_BIN=/shared/bin/vllm-router
export KV_AWARE_HYBRID_DEEPSEEK_V4_PRO_NVFP4_MODEL=/shared/models/nvfp4
export KV_AWARE_RESULTS=/shared/results/nvfp4-pd-run-001

# Slurm allocation: exactly two nodes, eight GPUs and >=48 CPUs/700 GiB per node.
# Obtain the allocation using your cluster's partition/account options.
export KV_AWARE_SLURM=1
export KV_AWARE_SLURM_IMAGE=/shared/images/router-ci.sqsh
export KV_AWARE_SLURM_MOUNTS=/shared:/shared
export KV_AWARE_SLURM_PYTHON=/opt/vllm-router-ci/.venv/bin/python
export NO_PROXY='*' no_proxy='*'
cd "$ROUTER_SOURCE"
python -m pytest -q -s -p no:cacheprovider \
  --confcutdir=tests/python/e2e/function/kv_aware \
  --basetemp="$KV_AWARE_RESULTS/pytest" \
  --junitxml="$KV_AWARE_RESULTS/results.xml" \
  'tests/python/e2e/function/kv_aware/test_kv_aware_hybrid_prefix_cache.py::test_kv_aware_hybrid_prefix_reuse_1p1d_nixl[deepseek_v4_pro_nvfp4-http]' \
  'tests/python/e2e/function/kv_aware/test_kv_aware_hybrid_prefix_cache.py::test_kv_aware_hybrid_prefix_reuse_1p1d_nixl[deepseek_v4_pro_nvfp4-grpc]'
```

Run this command **inside the Slurm allocation** (`salloc` or an `sbatch`
script), so `SLURM_JOB_NODELIST` is set. The controller must have the source
and router dependencies available. Choose a fresh results directory: pytest
clears its `--basetemp` directory. Create the parent results directory first.
The mounts must include the source, checkpoint and results; Hugging Face
snapshot symlinks also need their blob targets mounted. Add cache mounts to
`KV_AWARE_SLURM_MOUNTS` as needed. Worker containers do not mount the home
directory automatically.

Each worker verifies its GPU count, vLLM version, HTTP health and listener PID
ownership on its own node before publishing readiness. Both Slurm steps stay
owned by the fixture until teardown. Missing nodes, OOM, startup timeout or
an unavailable container fail the test. `prefill.log`, `decode.log`, the step
logs, readiness JSON, `cache_layout.json` and `router.log` are retained under
each test's temporary directory.

The earlier 16-GPU results in PR #639 used a standalone cross-node fixture.
Those results do not validate this newly checked-in deployment path or the
new expected-token assertions; rerun the commands above to validate them.


### ROCm smoke

The scheduled ROCm lane runs `qwen3_0_6b_rocm-grpc` through the same acceptance
fixture with one Qwen3-0.6B worker. It checks warm, partial and cold reuse against
worker metrics; it does not test multi-worker placement or P/D transfers.
The case declares seed 0 and a 16-token full-attention block. Older engines
without cache-group size diagnostics use the explicit worker block size only
for a single full-attention group. Hybrid layouts still require diagnostics.
The existing `mi300_2` preset is retained; this is one-worker execution, not a
change to host lease or GPU reservation policy.
