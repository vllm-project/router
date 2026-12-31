# Time to first HTTP output

`vllm_router_ttft_seconds{route,stream="true"}` measures the interval from
entry to the admission queue through the first complete SSE event carrying
generated output on Chat Completions, Completions or Responses.

The router counts text, reasoning, refusals and tool arguments. A comment,
a role, a tool name or a usage report cannot start the measurement.
A stream contributes at most one sample. A retry that finds an HTTP worker
after an empty pool includes the time spent waiting for that worker. Requests with `echo=true`,
errors before output, and streams without a complete output event are
excluded. An invalid JSON event or an event over the 1 MiB observation
limit before output stops measurement. The router forwards the bytes unchanged.

The observer reads plain SSE only. If a response still carries a content
encoding such as gzip, the router preserves the encoded bytes and headers
and skips the sample. For regular HTTP workers, request
`Accept-Encoding: identity`. In OpenAI mode, configure the upstream to
return uncompressed streams. This mode does not forward the client's
`Accept-Encoding` header.

This measures when the router produces output. A single event can contain
several tokens, and the client may receive it later.
