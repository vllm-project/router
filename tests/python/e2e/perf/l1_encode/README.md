# L1 prefix encoding cache (16k)

GPU perf for the router **L1 prefix encoding cache**. `qwen3_16k.json` is an
array of two tests, `test_qwen3_16k_l1on` and `test_qwen3_16k_l1off`. Each
item has its own `model`, `env`, `router`, `worker`, and `bench`. Each name is
one pytest class: it starts one worker and one router and keeps that pair for
every hit rate and concurrency in the test. L0 stays off.
`--enable-prefix-caching` stays on inside each test.

The number to compare is `wave.summary.encode_ms.p50` and
`wave.summary.encode_reuse.p50`. `ttft_ms` and `e2e_ms` include GPU prefill
and are the wrong column. `warmup` is the serial miss then hit and is not
inside `wave.summary`.

Context is **16k** (`bench.tokens` 16384), not the 128k manual run.
`--shape turns` is required. The default `split` cuts inside one message,
where L1 has no boundary, so encode time does not move.

## Run

The default model is the Hugging Face id `Qwen/Qwen3-0.6B` (`cases/qwen3_16k.json`).
Set `MODEL` to a local directory (or another id) to override it. That string is
the worker served name and the bench `--model`. `-s` (included in `-sv`) streams
worker and router logs. Run pytest on this file or directory.

```bash
export VLLM_RS=/path/to/vllm-rs
# optional local snapshot:
# export MODEL=/path/to/Qwen3-0.6B
# optional: export ROUTER_BIN=$PWD/target/release/vllm-router

python -m pytest -sv tests/python/e2e/perf/l1_encode/test_l1_encode.py::test_qwen3_16k_l1on \
  -k "hit0.30 and c4"
```

Omit the `::test_name` to run both tests. `::test_qwen3_16k_l1off` runs the other one.

| `-k` | Selects |
|------|---------|
| `test_qwen3_16k_l1on` / `test_qwen3_16k_l1off` | one test block |
| `hit0.30` | hit rate 0.30 |
| `hit0.99999` | hit rate 0.99999 |
| `hit0-` | hit rate 0 (`hit0` also matches `hit0.30` and `hit0.99999`) |
| `c1-` / `c4` / `c8` / `c16` | concurrency (`c1` also matches `c16`) |

Examples:

```bash
python -m pytest -sv tests/python/e2e/perf/l1_encode/test_l1_encode.py::test_qwen3_16k_l1off \
  -k "hit0.99999 and c1"

python -m pytest -sv tests/python/e2e/perf/l1_encode/test_l1_encode.py::test_qwen3_16k_l1on \
  -k "hit0- and c4"
```

Node ids look like `test_qwen3_16k_l1on::test_l1_encode[hit0.30-c4-r8]`.

## What one session does

1. **`test_qwen3_16k_l1on`:** start `vllm-rs` on GPU 0 (TP1, `--max-model-len 32768`, prefix caching on), wait for `/v1/models`, then start the router (`VLLM_ROUTER_L1_CACHE=1`, `VLLM_ROUTER_L0_CACHE=0`, `VLLM_ROUTER_STAGES=1`). Every hit rate and concurrency in this test shares that pair.
2. **`test_qwen3_16k_l1off`:** start a new worker and router (`VLLM_ROUTER_L1_CACHE=0`). Every hit rate and concurrency in this test shares that pair.
3. Each wave is `benches/backend/bench_prefix_kvhit.py` with `--shape turns --turns 8 --tokens 16384 --max-tokens 64 --warmup`.

Before an L1 retry, pytest restarts the worker and router so the failed attempt
cannot prime either cache. With an active case-level baseline and warmup
disabled, pytest starts a fresh stack before the first measurement as well.

Hit rates `0`, `0.30`, and `0.99999`. Concurrency `1`, `4`, `8`, and `16` (requests are twice the concurrency: 2, 8, 16, 32). `--max-num-seqs` is 16 because that is the highest concurrency. `0.99999` uses the same shape as any rate ≥ 0.99: the whole paragraph is shared turns, and only the last-turn tag changes.

| hit rate | L1 on `encode_reuse` | encode time vs L1 off |
|----------|----------------------|------------------------|
| 0 | about 0 (one boundary token) | small drop |
| 0.30 | near 0.30 | about 30% lower |
| 0.99999 | above 0.90, near 1 | more than 90% lower |

Pytest asserts the reuse band and request completion. Configured L1 On waves also
check mean Encode and Frontend against the fixed historical L1 Off reference for
the matching workload. At hit rate 0.30 and concurrency 4 or 16, both means may
be up to 5% above their references. L1 Off must report `encode_reuse` 0. The On
arm must log `L1 enabled`. `L1 disabled for this model` fails the On arm.

After the prompt is rendered, read `prompt_tokens` in the summary. If the worker rejects the prompt, raise `--max-model-len` and `--max-num-batched-tokens` in `cases/qwen3_16k.json`. Do not set them to 16384. Drop `--default-chat-template-kwargs` if this checkpoint's template does not use `enable_thinking`. A text Qwen does not need `--language-model-only`; set `L1_LANGUAGE_MODEL_ONLY=1` only for a VL checkpoint.

## Logs and artifacts

`-sv` prints `[vllm-rs]` and `[vllm-router]` lines as they arrive. When a scenario finishes it prints that wave's `ttft_ms`, `e2e_ms`, `encode_ms`, and `frontend_ms` (`min`, `p50`, `avg`, `max`) and the JSON path. Warmup is not printed. There is no cross-scenario summary. L1 Prometheus text is not printed. A `vllm_tokenizer_l1_bypasses_total` value above 0 fails the on arm.

Every measured wave writes one summary JSON per file under `tests/python/e2e/results/perf/l1_encode/l1on_<timestamp>/hit<rate>_c<concurrency>_r<requests>.json` (or `l1off_<timestamp>/`). Each arm reserves its own directory per session using a UTC `YYYYMMDD_HHMMSS_ffffff` timestamp, advancing by one microsecond on collision. Failed and diagnostic measurements use the same results directory. Later attempts append `-retry-N` before `.json`, preserving earlier reports. Each report records `ok` and `diagnostic_only`. Component diagnostics stay outside the results tree. The nightly dashboard copies `tests/python/e2e/results` only. See [baseline comparison](../README.md#baseline-comparison) for the performance checks and retry settings.

With L1 on, setting `VLLM_ROUTER_L1_VERIFY` to `1` or `true` adds a full encode
to the measured workload. These runs execute the functional checks and
save their summary JSON under `tests/python/e2e/results/perf/l1_encode/` with
`diagnostic_only=true`.

`PERF_TOKENS`, `PERF_MAX_TOKENS`, and `PERF_TIMEOUT` override the case JSON for both the worker preflight and the wave. The worker flags still have to cover `tokens + max_tokens + template`.

## Ports

Router `30000`, worker HTTP `8000`, gRPC `50051`, Prometheus `29000`. Edit `cases/qwen3_16k.json` if they are taken. These are not the ports used by `perf/grpc`.
