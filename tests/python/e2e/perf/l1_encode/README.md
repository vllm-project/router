# CPU L1 prefix-encoding performance

This suite runs the real Router and tokenizer against the in-repo Rust gRPC
mock. It needs CPU and RAM, tokenizer/config files, and the Router and mock
binaries. It does not start vLLM, load model weights, or use a GPU.

## Run the existing pytest suite

Build the same test mock implementation as a standalone Cargo example:

```bash
cargo build --release --bin vllm-router --example mock_vllm_rs_serve
python -m pip install -r .buildkite/requirements/l1-encode.txt
python -m pytest -sv tests/python/e2e/perf/l1_encode/test_l1_encode.py \
  -k "(hit0.30 or hit0.99999) and (c4 or c16)"
```

This nightly selector runs eight waves: two reuse targets, two concurrency
levels, and L1 on/off. Omitting the selector runs all 24 waves. Existing
`test_qwen3_16k_l1on` and `test_qwen3_16k_l1off` node IDs are retained.
The mock returns the configured output-token count through real gRPC/SSE
transport; request TTFT/E2E/TPOT include simulated generation, not GPU inference.
Use `encode_ms`, `frontend_ms`, and `encode_reuse` to assess L1.

## Tokenizer alignment

The default is the Qwen/Qwen3-4B-Instruct-2507 tokenizer, downloaded with an allowlist
that excludes model weights. A local tokenizer/model snapshot can be selected:

```bash
export VLLM_ROUTER_TOKENIZER=/path/to/tokenizer-snapshot
python -m pytest -sv tests/python/e2e/perf/l1_encode/test_l1_encode.py \
  -k "hit0.99999 and c4"
```

The snapshot must contain `config.json`, `tokenizer.json`, and
`tokenizer_config.json`, plus any referenced chat template files. A
`tokenizer.json` file path is normalized to its parent directory. The launcher
passes that directory to Router as `VLLM_ROUTER_TOKENIZER` and to the bench as
`MODEL_DIR`. If both variables are explicitly set, they must resolve to the
same snapshot; mismatches fail before either process starts.

`MODEL` selects the served model name and, in the absence of tokenizer overrides,
the tokenizer source. `ROUTER_BIN` and `MOCK_VLLM_RS_BIN` can select prebuilt
binaries. `PERF_TOKENS`, `PERF_MAX_TOKENS`, and `PERF_TIMEOUT` override the
measurement parameters. The mock output count follows `PERF_MAX_TOKENS`.

## Checks and results

Each L1 arm starts a fresh mock worker and Router, with L0 disabled and stage
metrics enabled. Waves reuse that arm's stack; retries of configured timing
gates start fresh processes. The suite keeps its request
completion, timing, L1 startup, reuse-band, and bypass checks. Failure to fetch
L1 metrics fails the on arm. L1 off requires zero encode reuse; high-reuse L1 on
requires reuse above 0.90. Shape remains `turns`, with eight turns and 16K input.

Results stay under `tests/python/e2e/results/perf/l1_encode/` and use a distinct
`cpu_mock` backend label. Attempts and failed measurements remain under
`tests/python/e2e/run/perf/l1_encode/`. Keep the existing fixed-baseline design:
each wave's `baseline_metrics` compares the measured raw milliseconds with
the configured `baseline`, using `improvement_pct` as its threshold. No
same-run L1-off reference or normalized ratio is computed.

Both `baseline` and `improvement_pct` are currently `null` for encode/frontend
metrics. Timing gates remain inactive while nightly runs collect several days
of CPU data on the dashboard. Functional checks and raw result publication
remain active. After reviewing those measurements, fill in positive fixed
baselines and numeric improvement targets for the same CPU lane, tokenizer
and workload; the existing gate and retry logic then applies. Old GPU timings
and percentages are not reused as CPU calibration.

Alternate models/tokenizers, no-warmup runs,
and `VLLM_ROUTER_L1_VERIFY=1` are diagnostic and do not publish as the default
baseline workload.

## Nightly CI

The L1 performance job is a separate step inside the nightly `CPU Test` group,
alongside Rust unit/integration and Python tests. A PR's `ready` label skips
only those three duplicate jobs; it does not skip L1 performance.

The nightly Rust build also builds and uploads
`target/release/examples/mock_vllm_rs_serve`. The existing L1 job downloads both
binaries and executes the same pytest selector in `rust:1.95.0-bookworm` on
`medium_cpu_queue_premerge`, with CUDA visibility disabled. It has no NVIDIA
hardware preset, image-build dependency, or ROCm-only exclusion. It installs
only the Python tokenizer and benchmark dependencies, and uploads the result
JSON and all attempt artifacts. The CPU job retains the nightly performance
retry policy and passes its Buildkite job identity into the Docker container.
