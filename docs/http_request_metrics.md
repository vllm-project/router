# HTTP Request Metrics

vLLM Router exports Prometheus metrics under the `vllm_router_` prefix for HTTP
generation routes (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`,
`/generate`, and `/inference/v1/generate`) on regular HTTP and vLLM P/D routers.
gRPC, EPD, OpenAI-provider proxy, and arbitrary transparent routes are excluded.

## Metrics Reference

| Metric | Type | Labels | Meaning |
| --- | --- | --- | --- |
| `vllm_router_active_requests` | Gauge | `model` | In-flight HTTP generation requests from admission through response body completion or drop (`unresolved` before selection, `unknown` if unlabeled, otherwise the worker's registered `model_id`). |
| `vllm_router_requests_cancelled_total` | Counter | `stage` | Client-abandoned requests, counted once at the active stage (`queued`, `routing`, `prefill`, `decode`, `streaming`). |
| `vllm_router_ttft_seconds` | Histogram | `route`, `stream="true"` | Router-observed time to the first SSE event carrying generated output (OpenAI routes only). |
| `vllm_router_input_tokens` | Histogram | `route` | Engine-reported input/prompt tokens from successful responses (OpenAI routes only). |
| `vllm_router_output_tokens` | Histogram | `route` | Engine-reported output/completion tokens from successful responses (OpenAI routes only). |
| `vllm_router_stage_requests` | Gauge | `stage` | Requests currently in a Router stage (`preprocess`, `route`, `prefill_dispatch`, `decode_dispatch`). |
| `vllm_router_stage_duration_seconds` | Histogram | `stage` | Wall-clock time spent in each Router stage (`preprocess`, `route`, `prefill_dispatch`, `decode_dispatch`). |
| `vllm_router_pd_handoff_total` | Counter | `result` | HTTP-observable outcomes of P/D handoff attempts (`ok`, `rejected`, `timeout`, `failed`). |
| `vllm_router_warm_remote_total` | Counter | `result` | Warm-remote KV lookup/read outcomes and candidate invalidations (`hit`, `miss`, `invalidated`). |

## Semantics to Know

- **Route coverage & Router-side TTFT**: Lifecycle, cancellation, stage, and HTTP handoff metrics cover all five HTTP generation routes; `ttft_seconds`, `input_tokens`, and `output_tokens` apply to the OpenAI routes (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`). `ttft_seconds` is emitted for streaming responses only (`echo=true` omitted) and includes Router admission queueing and routing overhead, so it will be higher than engine-only TTFT under load.
- **Bounded `model` label**: `vllm_router_active_requests` uses the selected worker's registered `model_id`, never a client-supplied model name.
- **Cancellations vs. upstream failures**: Upstream HTTP errors, timeouts, and completed responses do not increment `vllm_router_requests_cancelled_total`. When both P and D legs are in flight during a client disconnect, cancellation is attributed to `prefill`.
- **Final token usage**: Only clean completions with reported usage contribute to token histograms. For Chat and Completions streams, the final usage frame must have `choices: []`. When Router injects `include_usage` for a Program request, it also hides usage-only frames that omit `choices`, without counting them.
- **P/D timing**: `prefill_dispatch` covers the prefill HTTP exchange. `decode_dispatch` ends at decode response headers. These stages can overlap. Handoff and warm-remote metrics reflect HTTP responses and engine feedback, not physical KV transfer latency.
- **Warm reads**: A missing `pd_feedback` key produces no read outcome. With the key present, a positive unsigned integer `external_cached_tokens` counts as `hit`. All other values count as `miss`, including null feedback and missing or nonnumeric token counts. Rejected, expired or skipped candidates also count as `miss`. Removing a retained candidate counts as `invalidated`.
