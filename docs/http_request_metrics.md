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
- **Final token usage only**: `vllm_router_input_tokens` and `vllm_router_output_tokens` record final engine-reported usage on clean completions; responses without usage are omitted rather than recorded as zero.
- **P/D observability boundary**: `prefill_dispatch` covers the prefill HTTP exchange while `decode_dispatch` ends at decode response headers (overlapping during concurrent P/D execution). `pd_handoff_total` and `warm_remote_total` reflect HTTP-observable responses and engine feedback rather than physical KV transfer latency; rejected, expired, or skipped warm candidates count as `miss`, warm-read `hit`/`miss` outcomes require engine `pd_feedback` (omitted when absent), and `invalidated` counts removals of retained candidate state.
