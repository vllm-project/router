# Handling HTTP P/D errors

For `/v1/chat/completions`, `/v1/completions`, and `/v1/responses`, the router
preserves the worker's HTTP error status. Check `error.message` for the failing
stage (`prefill` or `decode`) when available.

This applies to direct and service-discovery HTTP P/D routing and to cold HTTP
Program chat and completion requests. Program warm-remote, gRPC P/D, and
worker-management requests have separate error handling.

| HTTP status | `error.type` | What to do |
| --- | --- | --- |
| 429 | `rate_limit_error` | Slow down and retry later. |
| Other 4xx | `invalid_request_error` | Check the request and your credentials before retrying. |
| 5xx | `server_error` | Retry with backoff only if the request is safe to repeat. |

If `Retry-After` is present, wait the specified number of seconds or until the
given date before retrying.

If a stream breaks after HTTP 200, treat the output as incomplete. The stream
may end without an error event or `[DONE]`.
