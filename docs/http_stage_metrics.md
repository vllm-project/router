# HTTP request stages

Use `vllm_router_stage_requests{stage}` to see where work is in progress.
The histogram `vllm_router_stage_duration_seconds{stage}` measures each
operation, so retries can contribute multiple samples. With prefill bypass
enabled, checking local KV reuse and committing to Decode is a separate
`route` operation after pair selection. It includes tokenization and ends
before dispatch. A deferred Decode selection also records a separate
`route` sample, even when a multi-prompt Completions batch skips Prefill.

Program P/D records each worker epoch recheck as a
`route` operation, including capability probes on a cold retry. Waiting
for a prefill permit is excluded.

| Stage | Interval |
| --- | --- |
| `preprocess` | Admission through request preparation |
| `route` | Worker selection and scheduling on each wakeup, excluding time suspended for Program capacity |
| `prefill_dispatch` | Prefill dispatch through receipt of the prefill body |
| `decode_dispatch` | Decode dispatch through receipt of response headers |

The router tracks Chat Completions, Completions, Messages (`/v1/messages`),
Responses and generation requests over HTTP. A gRPC-only pool starts no
HTTP preprocessing timer, including for requests rejected before dispatch.
A split request may run both dispatch stages at once. A request
that bypasses prefill only runs decode dispatch. A long response stream can
continue after both gauges reach zero. Use worker metrics for GPU execution
time and KV transfer time.
