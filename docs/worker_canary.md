# Idle worker generation canary

`--worker-canary-interval-secs N` (default `0`) enables a generation check in
the regular HTTP worker pool. The first check waits a full idle interval.
The Router sends a non-streaming, one-token `/v1/completions` request using
standard Completions fields, without vLLM-specific request extensions. It
sends the request directly to the idle worker using its registered HTTP probe
credential, if any, and the pinned DP rank when known. Unbound workers receive no
authorization header. The canary never falls back to the router-wide API key.
Redirects are not followed and count as failed probes.
It does not pass through user admission, routing, or request
metrics. There are at most four concurrent probes Router-wide, each bounded
by the existing health-check timeout. The check is local to the worker and
never sends a KV transfer envelope.

Passive health and canary health are independent gates. A 2xx is insufficient
to verify standalone support. A complete, normal one-token response verifies
it. Before then, failures are reported without excluding the worker. A 404,
405 or 501 before verification puts the worker on a slower retry cadence,
with at least eight configured intervals between probe starts. A successful
one-token probe returns it to the normal cadence. Once verified, consecutive
generation failures trip the generation gate at `--health-failure-threshold`.
`--health-success-threshold` consecutive generation successes clear that gate,
independently of passive health. The worker is eligible again only when both
gates pass. A passive 200 alone does not clear generation failure. Removing
or replacing a worker retires that registration's evidence and in-flight probe.
A same-URL replacement or delete followed by re-registration still waits for
existing Router requests at that endpoint to drain and for a full idle
interval before probing. Canary checks use the configured thresholds for all
eligible workers, including dynamic IGW registrations. This does not change
how IGW configures passive health.

The Router waits one configured interval after a sweep finishes before
starting the next one. Worker traffic must also have been idle for at least
the configured interval. A canary never delays new user traffic, and new user
traffic invalidates an overlapping probe's verdict. Requests sent directly to
an engine or through a different Router are not visible. P/D, EPD, gRPC,
external OpenAI providers and unpinned multi-rank workers are excluded.
That includes IGW registrations with `--intra-node-data-parallel-size` greater
than one.

- `vllm_router_worker_canary_total{result}` counts `ok`, `failed`, `timeout`,
  `unsupported` and `superseded` attempts.
- `vllm_router_worker_idle_seconds` is the longest Router-observed idle
  duration, in seconds, among eligible workers at the last sweep. It is zero
  if there are no idle eligible workers. Neither series has a worker URL label.
