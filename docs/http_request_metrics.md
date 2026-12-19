# HTTP Request Metrics

vLLM Router exports Prometheus metrics under the `vllm_router_` prefix for HTTP
generation routes (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`,
`/generate`, and `/inference/v1/generate`) on regular HTTP and vLLM P/D routers.
gRPC, EPD, OpenAI-provider proxy, and arbitrary transparent routes are excluded.

## Metrics Reference

| Metric | Type | Labels | Meaning |
| --- | --- | --- | --- |
| `vllm_router_active_requests` | Gauge | `model` | In-flight HTTP generation requests from admission through response body completion or drop (`unresolved` before selection, `unknown` if unlabeled, otherwise the worker's registered `model_id`, never a client-supplied name). |
| `vllm_router_requests_cancelled_total` | Counter | `stage` | Client-abandoned requests, counted once at the active stage (`queued`, `routing`, `prefill`, `decode`, `streaming`). |
| `vllm_router_ttft_seconds` | Histogram | `route`, `stream="true"` | Router-observed time to the first SSE event carrying generated output (OpenAI routes only). |
| `vllm_router_input_tokens` | Histogram | `route` | Engine-reported input/prompt tokens from successful responses (OpenAI routes only). |
| `vllm_router_output_tokens` | Histogram | `route` | Engine-reported output/completion tokens from successful responses (OpenAI routes only). |
| `vllm_router_stage_requests` | Gauge | `stage` | Requests currently in a Router stage (`preprocess`, `route`, `prefill_dispatch`, `decode_dispatch`). |
| `vllm_router_stage_duration_seconds` | Histogram | `stage` | Wall-clock time spent in each Router stage (`preprocess`, `route`, `prefill_dispatch`, `decode_dispatch`). |
| `vllm_router_pd_handoff_total` | Counter | `result` | HTTP-observable outcomes of P/D handoff attempts (`ok`, `rejected`, `timeout`, `failed`). |
| `vllm_router_warm_remote_total` | Counter | `result` | Warm-remote KV lookup/read outcomes and candidate invalidations (`hit`, `miss`, `invalidated`). |

## Reading the metrics

- All five routes report lifecycle, cancellation and stage metrics. P/D routes also report handoffs. Only the three OpenAI routes report TTFT and token counts.
- **TTFT** starts before admission and includes queueing and routing. The first generated SSE output ends the timer. Requests with `echo=true` are excluded.
- Upstream failures, timeouts and completed responses do not count as **client cancellations**. If the client disconnects with both P/D legs in flight, the Router records `prefill`.
- Only successful responses with reported **usage** contribute token counts. Non-streaming Chat and Completions responses require a non-empty `choices` array, even with HTTP 200.
- For `/v1/responses`, a JSON response or the response in a terminal SSE event must report `status: completed` or `status: incomplete` with `incomplete_details.reason: max_output_tokens` to count as successful. A buffered `queued` or `in_progress` response leaves the outcome open. A missing status or a pending status in a terminal event counts as a failure.
- For streaming Chat and Completions, the final usage frame must have `choices: []`. When Router injects `include_usage` for a Program request, it also hides usage-only frames that omit `choices`, without counting them.

## P/D timing and warm reads

`prefill_dispatch` covers the prefill HTTP exchange. `decode_dispatch` ends at decode headers. These stages can overlap. Handoff and warm-remote results come from HTTP responses and engine feedback. Use engine metrics for physical KV transfer time.

| Warm-remote observation | Result |
| --- | --- |
| No `pd_feedback` key | No read sample |
| Positive unsigned integer `external_cached_tokens` | `hit` |
| Other feedback, including null, missing or nonnumeric token counts | `miss` |
| Rejected, expired or skipped candidate | `miss` |
| Retained candidate removed | `invalidated` |
