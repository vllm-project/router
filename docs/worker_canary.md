# Idle Worker Generation Canary

Opt-in health probe (`--worker-canary-interval-secs`, default `0` / disabled)
that sends a direct, non-streaming 1-token `/v1/completions` request to idle
regular HTTP workers to verify they can still generate, not just answer `/health`.

## Configuration

```bash
vllm-router \
  --worker-urls http://worker0:8000 http://worker1:8000 \
  --worker-canary-interval-secs 60
```

| Flag | Default | Role |
| --- | --- | --- |
| `--worker-canary-interval-secs` | `0` | Idle interval (seconds) between canary sweeps (`0` disables canaries). |
| `--health-check-timeout-secs` | `5` | Per-probe timeout (reused from health checks). |
| `--health-failure-threshold` | `3` | Consecutive failures to exclude a verified worker. |
| `--health-success-threshold` | `2` | Consecutive successes to clear a canary block. |

In IGW mode, these Router health flags configure canary probes on dynamic workers, while passive `/health` checks on dynamic IGW registrations keep their default settings.

## How It Works

- **Eligibility**: Runs only on regular HTTP workers with a single rank or a pinned DP rank. P/D, EPD, gRPC, external OpenAI providers, and unpinned multi-rank IGW workers are excluded.
- **Cadence & isolation**: Waits one interval after each sweep and probes only workers idle in this Router for at least that interval (up to 4 concurrent probes Router-wide). Probes bypass admission, routing, and request metrics; overlapping user traffic takes priority and marks the probe `superseded`.
- **What counts as traffic**: Typed inference requests and transparent proxy requests reset the idle timer. Looking up or cancelling an existing response (`GET /v1/responses/{id}` or `POST /v1/responses/{id}/cancel`) does not. These calls query or cancel existing work.
- **Auth & redirects**: Uses only the worker's bound HTTP probe credential if configured (never falls back to the router-wide API key) and does not follow redirects.
- **Independent health gate**: Effective readiness requires both passive `/health` and the canary gate to pass. A valid probe returns one choice with a string `text`, `finish_reason` of `"length"` or `"stop"`, and `usage.completion_tokens == 1`. Empty text is valid for an immediate EOS if the engine counts one token. Zero tokens fail. A worker must pass one valid probe before failures can exclude it (`404`/`405`/`501` before verification backs off to `8x` the interval). Once verified, canary failures block routing independently of `/health`, and passive `200` responses alone do not clear a canary block.

## Metrics

Neither series includes a worker URL label.

| Metric | Type | Labels | Meaning |
| --- | --- | --- | --- |
| `vllm_router_worker_canary_total` | Counter | `result` | Canary probe outcomes (`ok`, `failed`, `timeout`, `unsupported`, `superseded`). |
| `vllm_router_worker_idle_seconds` | Gauge | — | Longest Router-observed idle duration in seconds among eligible workers at the last sweep (`0` if none are idle). |
