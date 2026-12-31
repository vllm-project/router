# HTTP Request Metrics

vLLM Router exports Prometheus metrics for `/v1/chat/completions`, `/v1/completions`,
`/v1/messages`, `/v1/responses`, `/generate`, and `/inference/v1/generate` on
regular HTTP and vLLM P/D routers. They exclude gRPC, EPD, the OpenAI provider proxy,
and custom transparent routes. The active request gauge follows the current
worker pool. If the pool is gRPC-only when a request enters the queue, the
request stays uncounted unless dispatch selects an HTTP worker. In that case,
counting starts at selection with the worker's model label. The same rule
applies when a retry selects a different transport.

Scrape `http://127.0.0.1:29000/metrics` by default. See [Metrics](../README.md#metrics)
to configure the Prometheus host and port.

## Metrics

| Metric | Type | Labels | Description |
| --- | --- | --- | --- |
| `vllm_router_active_requests` | Gauge | `model` | Requests currently in flight. |

## Labels

- `model` is `unresolved` while counting queued requests. After selection, it uses the worker's model ID
  or `unknown` if unavailable. P/D uses the selected decode worker's model ID
  even during prefill. If the router changes that selection at dispatch, the
  gauge moves to the final Decode worker, including for multi-prompt batches.

Count a request once across retries and parallel prefill and decode work.
Streaming requests stay active until the response ends or the client disconnects.
