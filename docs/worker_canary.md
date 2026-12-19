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

In Rust, `server::startup(config)` keeps canaries disabled. To opt in, call
`server::startup_with_worker_canary(config, Duration::from_secs(60)).await`.

| Flag | Default | Role |
| --- | --- | --- |
| `--worker-canary-interval-secs` | `0` | Idle interval (seconds) between canary sweeps (`0` disables canaries). |
| `--health-check-timeout-secs` | `5` | Per-probe timeout (reused from health checks). |
| `--health-failure-threshold` | `3` | Consecutive failures to exclude a verified worker. |
| `--health-success-threshold` | `2` | Consecutive successes to clear a canary block. |

In IGW mode, the Router uses these thresholds for canaries. Dynamic workers use the configured passive health settings. Check `workers[].is_healthy` in `GET /workers` for each worker’s health. IGW `/readiness` reports whether a router is registered.

## When probes run

- Only regular HTTP workers with a single rank or a pinned DP rank qualify. P/D, EPD, gRPC and external OpenAI providers are excluded.
- The Router waits one interval after each sweep and probes only workers idle for at least that long, up to four at a time.
- Typed inference and transparent proxy requests reset the idle timer. Looking up or cancelling an existing response (`GET /v1/responses/{id}` or `POST /v1/responses/{id}/cancel`) does not.
- Probes use only the worker’s configured credential and never follow redirects. They bypass routing, admission and user request metrics. Overlapping traffic marks the result `superseded`.

## How probes affect health

A successful probe returns one choice with a string `text`, a `finish_reason` of `length` or `stop`, and `usage.completion_tokens == 1`. Empty text is valid for an immediate EOS if the engine counts one token. A zero-token reply fails.

- Before the first success, failures do not block routing. HTTP 404, 405 and 501 slow retries to every eight intervals.
- After the first success, consecutive failures can block the worker. Only successful probes can clear this block at the recovery threshold. The worker must also pass passive health checks to receive traffic.

## Metrics

Neither series includes a worker URL label.

| Metric | Type | Labels | Meaning |
| --- | --- | --- | --- |
| `vllm_router_worker_canary_total` | Counter | `result` | Canary probe outcomes (`ok`, `failed`, `timeout`, `unsupported`, `superseded`). |
| `vllm_router_worker_idle_seconds` | Gauge | — | Longest Router-observed idle duration in seconds among eligible workers at the last sweep (`0` if none are idle). |
