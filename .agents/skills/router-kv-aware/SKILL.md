---
name: router-kv-aware
description: Configure, diagnose, or verify kv_aware routing in vllm-project/router. Use for vLLM KV event sources, hybrid layouts, missing prefix credit, or colocated and prefill/decode cache-placement validation.
---

# Configure and verify KV-aware routing

## Configure the worker and Router

Record the Router revision, worker release and served model, transport, and the
worker roles and DP ranks in the pool. Start with the deployment guide's
[version support](../../../docs/load_balancing/kv_aware.md#versions) and
[worked launch commands](../../../docs/load_balancing/kv_aware.md#deploy).

- For cache credit on a vLLM worker, enable prefix caching, pass
  `--prefix-caching-hash-algo sha256_cbor`, set
  `VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=0`, and configure incremental events
  with `--kv-events-config`. Use reachable live and replay endpoints, reserve
  separate port ranges per worker and rank, and use a fresh topic on restart.
  Follow the [event setup](../../../docs/load_balancing/kv_aware.md#set-the-event-ports)
  for the worker release's topic option.
- For colocated workers, set `--policy kv_aware` with `--worker-urls`. For P/D,
  set `--prefill-policy kv_aware` or `--decode-policy kv_aware` on the intended
  stage. A P/D stage without an override inherits `--policy`. Use a single
  transport and explicit worker URLs for gRPC P/D. Match the worker connector
  and roles. Explicit [`--pd-pair` mappings](../../../docs/load_balancing/kv_aware.md#pd-worker-pairs)
  require KV-aware Prefill and Program scheduling disabled. Map each configured
  Prefill base URL to its allowed Decode base URLs. Event source rank order is
  configured separately.
- Prefer reported layouts and event endpoints. A simple single-group worker
  can use a derived layout when it meets the guide's prerequisites. Use
  `--kv-hybrid-layout` to supply missing cache groups and hash rules. If the
  worker cannot report publishers, use `--kv-event-source` for colocated or
  `--pd-kv-events` for P/D, plus the matching publisher topic, replay endpoint,
  served model and block size as applicable. List static endpoints and topics
  in DP-rank order. See [layout selection](../../../docs/load_balancing/kv_aware.md#choose-a-layout-configuration)
  and [static event endpoints](../../../docs/load_balancing/kv_aware.md#static-event-endpoints).

## Diagnose missing credit

- Confirm the candidate worker has the right model, stage, rank, and supported
  cache layout. Check live or replay progress under `vllm_router_rs::kv_index`
  and match the layout to worker group sizes, hash block size, seed, and
  speculation settings. On `worker-reported KV layout rejected`, read the
  reported reason before changing the layout. Eligible workers can still route
  by load when evidence is missing. With `--kv-event-strict-recovery`, history
  loss prevents credit until complete recovery or a worker KV cache clear.
- Trace [request preparation](../../../src/backend/preprocess.rs). HTTP text or
  chat may need worker render support (`--enable-scale-out` when required by
  vLLM). Simple text completions can use `/tokenize`. Explicit token IDs can
  be scored directly. gRPC scores the prepared IDs sent to the worker. If HTTP
  preparation fails, preserve the original request; that worker gets no cache
  credit. Check adapter, cache salt, and extensions before assuming a hit.
- Decode uses logical context load, with request count if length is unknown.
  Marginal Decode credit needs matching Decode events, token IDs, and usable
  pricing across eligible candidates. HTTP text/chat uses full context. See
  [P/D decode load](../../../docs/load_balancing/README.md#pd-decode-load) and
  [gRPC endpoint limits](../../../docs/backend/grpc.md#api-compatibility).

## Verify with the matching evidence

Use the [worked cache smoke](../../../docs/load_balancing/kv_aware.md#check-cache-reuse):
warm a fresh token-ID prompt in an idle pool with one scored worker, wait for
Router event application, and repeat the identical prompt. Compare deltas.
`vllm_router_kv_placement_lookups_total{result="hit"}` counts lookups where the
Router index found reusable prefixes. Check `KV prefix decision` for colocated
selection or `P/D admission` for Prefill selection in the debug logs. Check the
scored worker's `vllm:prefix_cache_hits_total` for actual reuse, using Prefill
in the P/D smoke.
A P/D transfer claim needs a request that requires remote KV, successful
completion, and connector-specific Decode evidence such as NIXL's
`vllm:nixl_bytes_transferred_sum`.

For changes, choose focused [Rust hash fixtures](../../../src/kv_index/request_hash.rs),
[Python placement fixtures](../../../tests/python/integration/load_balancing/test_kv_aware.py)
or [hybrid CPU fixtures](../../../tests/python/integration/load_balancing/test_kv_aware_hybrid.py)
for the affected path. For example, check hashing or load fallback with the
matching Router build and Python package:

```sh
cargo test --features cpu,ready --lib sha256_cbor_matches_independent_vllm_goldens
python -m pytest tests/python/integration/load_balancing/test_kv_aware.py::test_kv_aware_missing_kv_metadata_uses_load -m "ready and cpu"
```

Use [hybrid worker acceptance](../../../tests/python/e2e/function/kv_aware/README.md)
to verify real cache accounting with the claimed model, worker, and topology.
