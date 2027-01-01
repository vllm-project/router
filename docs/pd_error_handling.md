# Handling HTTP P/D errors

The router preserves HTTP 4xx and 5xx status codes returned by the Prefill
or Decode worker, even if it cannot read the error body.

The router returns a normalized JSON error response. `error.code`
defaults to the HTTP status as a string. For 4xx responses, the router
may preserve the worker's original error code and message details.

If no upstream HTTP status is received, the router returns 504 for
timeouts and 502 for other transport failures.

Direct and service-discovery HTTP P/D routing use this behavior for
`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/generate`, and
`/inference/v1/generate`. It also applies to cold HTTP Program chat and
completion requests. Program warm-remote, gRPC P/D, and worker-management
requests have separate error handling. Check `error.message` for the failing
stage (`prefill` or `decode`) when available.

| HTTP status | `error.type` | What to do |
| --- | --- | --- |
| 429 | `rate_limit_error` | Slow down and retry later. |
| Other 4xx | `invalid_request_error` | Check the request and your credentials before retrying. |
| 5xx | `server_error` | Retry with backoff only if the request is safe to repeat. |

If `Retry-After` is present, wait the specified number of seconds or until the
given date. If that exceeds your retry budget, stop retrying.

If a stream breaks after HTTP 200, treat the output as incomplete. The stream
may end without an error event or `[DONE]`.
