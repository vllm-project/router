# HTTP prefill to decode handoffs

`vllm_router_pd_handoff_total{result}` counts split HTTP attempts through
the point where Decode accepts the request. For parallel dispatch, the
router waits for the Prefill result as well. A refusal or dispatch error
can end the attempt earlier. Each attempt contributes at most one result.

| Result | Observation |
| --- | --- |
| `ok` | Successful Prefill and successful Decode response headers |
| `rejected` | A worker returned a client error other than 408 |
| `timeout` | Dispatch timed out or a worker returned 408 or 504 |
| `failed` | Other transport, protocol, metadata or worker errors |

When a cached push needs no Prefill metadata, a missing or non-object
acknowledgement is optional. An explicit Prefill failure, including a choice
with `finish_reason` set to `error` or `abort`, counts as `failed` even if
Decode succeeds or times out. This does not change the HTTP status.
When static Mooncake Decode fails first, the router returns its error
immediately and records the result after the Prefill response is drained.

For Responses, a `queued` or `in_progress` Prefill reply leaves the outcome
open. A Decode failure still counts, but a successful Decode response alone
cannot confirm a successful handoff.

A cold retry after a failed warm read opens a new attempt. Prefill bypass,
local append and requests still waiting for admission have no split
handoff. A later generation error cannot change an accepted handoff.
Use the worker's KV transfer metrics to check the underlying transfer.
