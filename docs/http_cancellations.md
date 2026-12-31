# HTTP request cancellation

`vllm_router_requests_cancelled_total{stage}` counts an HTTP generation
request when its handler or unfinished response body is dropped. A client
disconnect is one cause. A server that cancels a handler can produce the
same signal. Each request increments at most one series.

| Stage | The router was waiting for |
| --- | --- |
| `queued` | Admission or Program capacity |
| `routing` | Request preparation, worker selection or epoch checks, including on a cold retry |
| `prefill` | The Prefill worker, including parallel dispatch while Prefill is outstanding |
| `decode` | A regular worker or the Decode worker |
| `streaming` | Delivery of an event stream |

A request queued with only gRPC workers is excluded. If an HTTP worker
replaces them before dispatch, tracking starts at HTTP dispatch. Selecting
gRPC Prefill and Decode workers stops tracking even when the registry also
contains HTTP workers for other models.

A completed response, a reported upstream failure or a body error ends
tracking. The counter covers HTTP Chat Completions, Completions, Messages
(`/v1/messages`), Responses and generation routes, including EPD. Chat encoder
preparation counts as `routing` until the worker dispatch starts. Worker
timeouts have their own error counters.
