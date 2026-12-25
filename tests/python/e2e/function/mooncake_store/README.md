# Mooncake Store functional coverage

One directory contains **65 CPU mock cases and three physical cases**, both in
ready CI. Heavy vLLM imports and model downloads are lazy and GPU-only.

## Files and existing helpers

| File | Responsibility / reuse |
| --- | --- |
| `test_mooncake_store.py` | Grouped CPU assertions. |
| `runtime.py` | Store events/credit; reuses `e2e.helpers.kv_runtime.Scenario`, `Worker`, `WorkerGateway`, `ResponseGate`, `wait_for`, `KvEventProxy` and `mock_worker.kv_store`. |
| `test_mooncake_store_real.py` | Two configured restore checks and one automatic-discovery check, one worker per GPU. |
| `real_worker.py` | Native Store inventory/checkpoints and output oracle; reuses `helpers.launch` for worker launch, health, leased ports and cleanup, `helpers.process` for Master/Router lifecycle and argv, `e2e.helpers.kv_runtime.wait_for`, shared log parsers and `kv_events.batch_events`. Includes the read-only layout probe. |
| `conftest.py` | Mock/real fixtures; pinned downloads use `huggingface_hub.snapshot_download` and CI's existing HF cache/token setup. |

No separate test image, download CLI or resource-monitoring framework is needed.
Store-specific publication, inventory and checkpoint assertions remain here.

## CPU scenarios

| Group (cases) | Small scenarios / example |
| --- | --- |
| Discovery (13) | Automatic/manual access, disabled subscription, invalid/changing/first reports. Manual binding overrides discovery; RAM 64 earns 38. |
| Placement (3) | Store vs GPU, overlap and load. RAM 64 beats GPU 32; overlapping GPU 32+RAM 64 earns 51. |
| Completeness (12) | Full/incomplete blocks, missing shards/chunks, hybrid checkpoints, joint/coarse/sliding boundaries. With 16-token blocks,23/32-token inputs earn 9; a33-token control earns 19. |
| Media (7) | RAM/disk/mixed shards, tier runs and independent copies. RAM 64 earns 38; disk64 earns 19. |
| Isolation (6) | Tenant, backend, DP rank, full/hybrid models and LoRA. Same-hash foreign attention/state cannot complete an own-model prefix. |
| Invalidation (5) | Remove, scoped clear, GPU fallback, rebuild and batch order. GPU 16+Store 64 credit 44 falls to local 16. |
| Recovery (16) | Framing/sequence faults, reconnect, ignored events, fresh gap writes, metrics, restart, late Master and final-binding TTL. Fresh writes rebuild credit after history loss. |
| P/D (3) | Prefill choice, Mooncake Decode selection/reservation/release and paired NIXL behavior. Store-backed consecutive choices differ from cold rotation; NIXL keeps rotation. |

Cold mocks report zero actual cached tokens. These checks establish routing and
credit, not physical transfer. A control prefix in the following ordered batch
fences Store changes. The two idle cases use a debug-only 5-second TTL and wait
0.5/7 seconds; production/release TTL remains 60 seconds. The suite uses only
standard ready/hardware marks. CI selects the two serial TTL cases by function
name with `-k`, without an additional timing marker.

## Physical checks: vLLM 0.30.0, L4 x 2

| Case | Actual checks |
| --- | --- |
| `full-full-same-full-block` | Qwen3-0.6B A writes real KV; GPU-cold B restores. Final-token cap and 3U+1 positive control. |
| `hybrid-hybrid-same-incomplete-block` | Qwen3.5-0.8B restores attention/state; actual checkpoint deletion yields zero reuse; genuine engine writes rebuild restoration. |
| `hybrid-hybrid-same-automatic-discovery` | Reuse the Qwen3.5-0.8B hybrid engines, start Router without `--kv-hybrid-layout`, require both real workers to report Store access, then verify attention/state restoration, Router credit, physical reads and output. |

U is the LCM of reported hash/GPU-block/Store-chunk units. Full input is 3U;
hybrid input is 3U+U/2. Genuine 2U/3U/4U seeds plus a trailing token establish the
native object inventory. Reuse requires all attention objects and an exact
state checkpoint, capped before the final input token. RAM credit is floor(reuse x 0.6).

The two configured restore cases use the 0.30 read-only worker extension to query
native prefixes/chunks through `/collective_rpc` and cross-check GPU groups and
partial-hit behavior, then supply `operator-layout.json` through
`--kv-hybrid-layout`. Automatic Store discovery
is also checked by the separate positive real-worker case. That case never supplies
the extension's layout to Router and does not skip or expect failure when a Store
report is missing. It retains the raw responses in `automatic-capabilities.json`
and the actual argv in `router-automatic-command.json`. Each pair owns a separate
real Master/pool, tenant `default`; cleanup touches only test-owned processes/data.

The positive automatic-discovery case currently fails on the pinned vLLM 0.30.0:
the production plugin cannot import `vllm.distributed.mooncake_store`, and both
workers omit the Store report. This compatibility gap is tracked in
[issue #800](https://github.com/vllm-project/router/issues/800). The case remains
enabled and fails normally, so the ready GPU job stays blocked until automatic
reporting works on 0.30. The two configured restore controls pass independently.

Probes assert exact Router credit, actual cached/external-hit tokens, successful
load bytes, zero connector errors and exact text. Full Qwen3 uses invariant mode 1
and a cold baseline. Hybrid GDN rejects invariant mode: B independently warms
2U+1 then 3U+1 inputs and probes the target, requiring GPU cached counts 0/2U/3U
and **zero external hits/read bytes**. Positive restores match this equivalent
GPU-checkpoint baseline; zero reuse matches cold execution. Both references and
counters are retained. This does not claim general hybrid determinism or
all-cold/restore equivalence. Native clear/publication fences remain enforced.

## Run and ready CI

Use the existing native debug build and mock requirements:

```bash
cargo build --locked --bin vllm-router
python -m pip install -r .buildkite/requirements/kv-reliability.txt
export ROUTER_BIN="$PWD/target/debug/vllm-router"
python -m pytest --confcutdir=tests/python/e2e/function/mooncake_store \
  tests/python/e2e/function/mooncake_store/test_mooncake_store.py \
  -m 'ready and cpu' -k 'not test_last_worker_detach_retains_only_within_idle_ttl' -n4 --durations=10
python -m pytest --confcutdir=tests/python/e2e/function/mooncake_store \
  tests/python/e2e/function/mooncake_store/test_mooncake_store.py \
  -m 'ready and cpu' -k 'test_last_worker_detach_retains_only_within_idle_ttl' --durations=10
```

Ready's existing Python job runs those commands after its shared debug build,
reusing `setup_kv_reliability.sh` and its artifact handling. The ready GPU step
`mooncake-store-smoke` reuses `mirror_hardwares: l4_2` and the repository CI image
(vLLM 0.30.0 plus Mooncake CUDA13 0.3.14/system libraries). The job reinstalls the
current worker-layout plugin without rebuilding Rust, then selects only:

```bash
python -m pytest --confcutdir=tests/python/e2e/function/mooncake_store \
  tests/python/e2e/function/mooncake_store/test_mooncake_store_real.py \
  -m 'ready and L4 and cuda and cards_2' --durations=10
```

Models download automatically at fixed revisions using the existing HF cache.
`MOONCAKE_REAL_MODEL_MANIFEST` can reuse pinned local snapshots for offline debug
runs; CI does not require it. Workers use TP1, eager execution, context 4096,
1 GiB KV and 1 GiB CPU Store each. A uses the first allocated GPU and B the second.
TCP requires a real LAN interface, not loopback-only Docker. Selected physical
cases fail if prerequisites are missing; there is no silent GPU/mock fallback.

CI retains JUnit, logs and `evidence.json` with actual layouts, pinned revisions,
source/binary fingerprints, baseline counters, inventories and probe results.
Cold model download/kernel compilation count toward CI runtime; warm-cache
observations are not cold CI budgets.

The consolidated 0.30 validation passed 63 ordinary mock cases with four pytest
workers in **70.14 s**, two serial TTL cases in **25.77 s**, and two physical
cases/five probes in **211.84 s**. All 123 existing pipeline regression tests
passed, including the added job filtering and CPU failure/artifact cases.
Automatic model preparation was exercised against cached pinned snapshots
without a manual manifest. Runtime validation used a native **debug Router** on
two L20 GPUs with warm compiler caches; the actual L4 release CI job, fresh model
downloads, cold image preparation and the full existing CPU job remain unmeasured.
The two CPU session times are not a measured whole-job wall time. The PR retains
per-case durations and the numerical-control evidence.

The exact pool lookup-to-commit race remains outside this Python suite. Existing
coverage is
[`store_revocation_preserves_local_prefill_and_decode_occupancy`](../../../../../src/policies/kv_aware/tests/mooncake_store.rs)
and native-worker [`test_kv_credit_revalidation.py`](../../reliability/test_kv_credit_revalidation.py).
Different-real-model interoperability remains outside the two physical checks.
