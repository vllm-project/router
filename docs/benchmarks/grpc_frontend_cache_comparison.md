# L0 and L1 tokenizer cache benchmarks for gRPC chat

The Rust gRPC chat frontend can reuse token IDs in two ways. L0 looks up the
complete rendered prompt. L1 reuses token IDs up to a cached boundary and
encodes the remaining text. Each measurement below switches one cache off and
on while the other stays off. Read each arrow as **cache off → cache on** for
the same workload. The two benchmarks use different inputs and units.
[Roadmap #348, deliverable 7](https://github.com/vllm-project/router/issues/348)

## Previously published results

The examples below use one in-flight request. In the L0 CPU fixture, each
number is the median of the corresponding percentile across three runs. The
L1 CPU report gives encode P50 for one two-second window per configuration.

| CPU mock benchmark | Published workload and concurrency | Selected case | Encode P50 (µs) | Mock request P50 (ms) |
| --- | --- | --- | ---: | ---: |
| L0, #340 | 200 B, 16 KiB, 128 KiB of user-message text at concurrency 1 and 8 | 16 KiB, cycle through 64 warmed prompts | 1,329.55 → 7.13 | 1.669 → 0.312 |
| L0, #340 | Same sizes and concurrency | 16 KiB, unique prompts | 1,286.88 → 1,257.00 | 1.630 → 1.599 |
| L1, #374 | 2,048 and 8,192 rendered tokens at concurrency 1, 4, 8, 16, 32 and 64 | 2,048 tokens, 0% target reuse | 235 → 273 | —¹ |
| L1, #374 | Same sizes and concurrency | 2,048 tokens, 70% target reuse | 313 → 154 | —¹ |

¹ #374 describes request latency at concurrency 1 as near 44 ms across arms.
The report specifies the percentile only for encode time (P50). Measured token reuse was 0.05%
and 71.2% for the two L1 cases above. The full L1 sweep also includes 30%
and 99.99% targets. The L0 fixture also covers mixed traffic, cache churn and
oversized entries. [#340](https://github.com/vllm-project/router/pull/340) ·
[L0 fixture CSV](https://gist.github.com/jiannan-17/1182e25b972ac63e45d8eb42c4a4dbea/8c1f1b9bd870e5b2053023de2a176d1bb348b377#file-grpc_frontend_l0_fixture_linux-csv) ·
[#374 CPU and GPU reports](https://github.com/vllm-project/router/pull/374)

### Published model-serving measurements

Both reports also measured real model workers with worker-side KV prefix
caching enabled in both arms. TTFT is client time to first token. All
latencies below are in milliseconds.

| Source and workload | Concurrency | Statistic | Encode | Frontend | TTFT | End to end |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| #340, Qwen2.5-7B-Instruct on A100, repeated 128 KiB prompt (29,169 tokens) | 1 | P50 | 1.275 → 0.055 | — | 44.23 → 42.66 | 384.48 → 383.09 |
| #374, Qwen3.8-27B, ~16.4k tokens, 99.8% measured reuse | 8 | P50 | 1.73 → 0.239 | 1.90 → 0.411 | 349 → 339 | 1,001 → 982 |
| #374, Qwen3.8-27B, ~130.7k tokens, 99.94% measured reuse | 8 | Mean | 16.16 → 0.81 | 19.45 → 4.26 | — | — |

Dashes mark metrics omitted from these examples.
[#340 serving report](https://gist.github.com/jiannan-17/1182e25b972ac63e45d8eb42c4a4dbea/8c1f1b9bd870e5b2053023de2a176d1bb348b377#file-grpc_frontend_l0_runpod-md) ·
[#374 serving report](https://github.com/vllm-project/router/pull/374)

## Cloud CPU measurements, 2026-12-10

The run used an AMD EPYC 9V74 VM with five visible logical CPUs, a four-core
cgroup quota and a 16 GiB memory limit. Both tests used the same Rust 1.95.0
release binary, an in-process mock gRPC worker, local tokenizer fixtures,
eight Tokio threads and one in-flight request. L0 warmed 64 prompts per
case. L1 warmed one shared history and varied the last user turn. Each
repetition measured five seconds per configuration, with the cache off first.
[Benchmark code at the measured revision](https://github.com/vllm-project/router/blob/b95a0cffd1947a0556ddb79799fce146ef2d8145/tests/rust/grpc_frontend_bench.rs)

Each latency is the median of three per-run percentiles. Request counts sum
the three timed windows and exclude warmup. Mock request latency runs from
frontend preparation through consumption of the gRPC response body.

| Workload | Observed reuse with cache on | Requests | Encode P50 (µs) | Encode P99 (µs) | Mock request P50 (ms) | Mock request P99 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| L0, 16 KiB, hot64 | 100% of requests hit | 337 → 342 | 966.83 → 6.47 | 5,533.62 → 91.39 | 43.983 → 43.972 | 54.462 → 46.089 |
| L0, 16 KiB, cold | 0% of requests hit | 337 → 339 | 1,006.77 → 1,227.89 | 3,983.44 → 4,109.00 | 43.967 → 43.969 | 60.441 → 48.172 |
| L1, 2,048 tokens, 0% target reuse | 0.05% of tokens reused | 340 → 341 | 266.49 → 280.65 | 2,810.57 → 1,845.93 | 43.970 → 43.969 | 53.486 → 47.907 |
| L1, 2,048 tokens, 70% target reuse | 71.16% of tokens reused | 342 → 341 | 303.72 → 215.46 | 1,275.29 → 643.47 | 43.923 → 43.907 | 45.930 → 45.133 |

**L0 hot-set variability.** With L0 enabled, encode P50 was **124.47, 6.47
and 6.13 µs** in run order. All three runs had a 100% hit rate. The reported
6.47 µs is the middle observation. The measurements do not establish why the
first run took longer. [Per-run JSONL, including hits and misses](grpc_frontend_cache_cpu_2026-12-10.jsonl)

L1 targeted 2,048 tokens. The sample prompts rendered to 2,048 tokens at 0%
target reuse and 2,049 at 70%. Across 2,719 timed requests, reuse reduced
median encode time for hot64 and the shared-history case. Cold L0 and
near-zero-reuse L1 both increased median encode time. Mock request P50
stayed close to 44 ms in all four cases. Each window contained about 110
requests, so individual slow requests can affect P99. The #340 fixture also
explicitly set TCP_NODELAY on accepted sockets. Socket configuration and
host differences limit comparisons of absolute request times across reports.

## Reproduce the cloud CPU measurements

On a Linux host with the Router Rust build prerequisites, run the following
from a fresh checkout of the repository. The fixtures run locally without
model weights or a GPU. The exact test filters keep the two cache benchmarks
separate. Each invocation prints one JSON record per configuration.

```bash
git switch --detach b95a0cffd1947a0556ddb79799fce146ef2d8145
unset VLLM_ROUTER_TOKENIZER VLLM_ROUTER_MODEL VLLM_ROUTER_STAGES
export VLLM_ROUTER_BENCH_CONCURRENCY=1 VLLM_ROUTER_BENCH_MEASURE_SECS=5
export VLLM_ROUTER_BENCH_SIZES=16384
export VLLM_ROUTER_BENCH_TOKENS=2048 VLLM_ROUTER_BENCH_REUSE=0,70

for repeat in 1 2 3; do
  for cache in l0 l1; do
    cargo +1.95.0 test --locked --release --features cpu,ready \
      --test grpc_frontend_bench "grpc_frontend_${cache}_overhead" \
      -- --exact --ignored --nocapture || exit 1
  done
done
```
