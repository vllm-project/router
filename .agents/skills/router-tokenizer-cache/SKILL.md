---
name: router-tokenizer-cache
description: Configure, diagnose, or verify vLLM Router's gRPC L0 full-input and L1 prefix encoding caches. Use for cache misses, bypasses, token parity, frontend timing, or separating Router encoding from backend KV reuse.
---

# Work on Router tokenizer caches

## Configure the path

Confirm the worker transport, API, loaded tokenizer assets, rendered prompt
shape, and effective `add_special_tokens`. The gRPC frontend sends token IDs.
The encoding flags are ignored by nonempty HTTP worker pools. Regular gRPC
text completions default `add_special_tokens` to true, while chat defaults to
false. Static gRPC P/D completions accept token IDs only. Check the
[gRPC contract](../../../docs/backend/grpc.md#api-compatibility) for the route.

- L0 and L1 are off by default. Start the Router with `VLLM_ROUTER_L0_CACHE=1`
  or `VLLM_ROUTER_L1_CACHE=1` for the layer under test. Read the
  [L0 limits](../../../docs/backend/grpc.md#optional-l0-encoding-cache) and
  [L1 limits](../../../docs/backend/grpc.md#optional-l1-prefix-encoding-cache)
  before changing capacity. The configured byte limits are cache estimates.
- L0 reuses a complete deterministic encoding for the same rendered text,
  tokenizer instance, special-token option, and `cache_salt`. A hit serves
  all IDs and skips L1. Rendering still runs per request.
- L1 reuses token IDs through the longest eligible added-token boundary in a
  previously seen rendered prompt for the same tokenizer instance and salt.
  It encodes the rest. Pre-tokenized prompts bypass both layers. L1 also skips
  `add_special_tokens=true` and needs a compatible tokenizer and boundary.

## Diagnose reuse and correctness

1. Start with one exact repeat for L0, or two requests with shared earlier
   turns and a changed final turn for L1. For an isolated L1 check, turn L0
   off. Confirm that the requests exercise the same model and salt and pin the
   tokenizer and template assets. Cold unique text can legitimately miss. A
   raw text split inside one message may give L1 no safe boundary.
2. Compare metrics before and after the request. Inspect L0 hit, miss,
   oversized, and eviction counters under `vllm_tokenizer_cache_*`. For L1,
   look at `vllm_tokenizer_l1_*` lookups, cached and encoded tokens, evictions,
   and `vllm_tokenizer_l1_bypasses_total{reason}`. Check load logs if a tokenizer
   cannot use L1 at all. `VLLM_ROUTER_STAGES=1` exposes `encode_cached_tokens`
   in `x-router-stages`. This tracks retained tokens after truncation and can
   include either cache layer, so compare the layer-specific metrics.
3. If IDs differ, compare cache-on and uncached output for the same rendered
   prompt at the dispatch boundary. For an isolated L1 diagnostic run,
   `VLLM_ROUTER_L1_VERIFY=1` computes a full encoding, logs a mismatch, returns
   the full IDs, and disables L1 for that model. Keep verification mode out of
   performance timing. Start in `src/backend/encode_cache.rs` and
   `src/backend/l1_encode_cache/` for key, boundary, and fallback behavior.

## Verify at the right boundary

Use the focused CPU fixtures for token parity and forwarding. They run with
local assets and mock workers for these cases.

```sh
cargo test --features cpu,ready --test grpc_frontend_l0 grpc_frontend_cache_parity_metrics_streaming_and_retries
cargo test --features cpu,ready --test grpc_frontend_l1 l1_matches_uncached_for_qwen_template_with_tools_and_special_text
cargo test --features cpu,ready --test grpc_frontend_bench l1_bench_prompts_hit_the_requested_reuse
```

For timing, use the [L0 benchmark](../../../docs/benchmarks/grpc_frontend_l0.md)
or [L1 benchmark](../../../docs/benchmarks/grpc_frontend_l1.md). For a
deployment claim, use the [real-worker L1 scenario](../../../tests/python/e2e/perf/l1_encode/README.md)
or its documented client workload. Toggle the Router cache and keep the worker,
model, backend KV settings, and warmup matched between runs. The L1 E2E checks
reuse and request completion. Compare Router `encode_ms`, `frontend_ms`, and
reuse separately from client TTFT, end-to-end time, and backend KV hits. A
client speedup needs evidence from the matched client timings.
