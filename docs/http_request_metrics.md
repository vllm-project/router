# HTTP request metrics

These Prometheus series use the `vllm_router_` prefix. This covers known HTTP
generation routes on the regular and vLLM P/D routers, not the gRPC, EPD,
OpenAI-provider proxy or arbitrary transparent paths.

- `active_requests{model}` starts before HTTP admission and lasts until the
  response body ends or is discarded. It uses the selected worker's registered
  model (or `unknown` for an unlabeled worker), with `unresolved` before
  selection. Caller-supplied model names are not metric labels.
- `requests_cancelled_total{stage}` attributes abandonment once. Waiting in
  the HTTP admission queue, for Program scheduler dispatch or for a Program
  Prefill permit is `queued`.
  HTTP preprocessing, selection and retry backoff are `routing`. Waits on
  P or D are `prefill` or `decode`. While
  both P and D are outstanding, P wins because it gates the response. After
  handing a successful streaming body to HTTP, the stage is `streaming`.
  An observed terminal event, upstream error or timeout is not cancellation.
- `ttft_seconds{route,stream}` observes the first complete SSE event with
  generated output at the Router's outgoing body boundary. It includes
  admission queueing and Router overhead and is neither client wire latency
  nor engine sampling time. There is no non-stream TTFT. The legacy
  `first_token_ms` diagnostic is unchanged.
- `itl_seconds{route}` is proposed as the Router-observed time between
  adjacent output-bearing SSE deliveries that each confirm exactly one token
  from the same choice via token IDs or corresponding logprobs. It needs
  maintainer confirmation. There is no sample across a multi-token,
  uncountable or co-delivered batch, even if the P/D usage rewriter later
  splits that batch. No in-frame timing is inferred.
- `input_tokens{route}` and `output_tokens{route}` use final engine-reported
  usage on successful responses. JSON usage is recorded on clean completion.
  Chat and Completion SSE require a final usage-only event, `[DONE]` and
  clean EOF. Responses SSE requires a successful terminal event and clean
  EOF. A Responses result with `status: "incomplete"` is successful only
  when its reason is `max_output_tokens`. This applies to JSON and to
  `response.completed` or `response.incomplete` SSE terminal events.
  An error after usage suppresses it. An engine `finish_reason: "abort"` on
  any Chat or Completion choice is a failure in both JSON and SSE, even
  if usage and `[DONE]` follow in the stream. A Responses object still marked
  `queued` or `in_progress` never supplies final usage, whether it arrives as
  JSON or inside an SSE terminal event. Missing usage is not zero. The metrics
  do not ask engines for additional usage or change what a caller receives.

The SSE observer understands Chat content, reasoning, refusal and tool/function
**argument** deltas, Completion text, and Responses text, refusal, reasoning and
function-argument deltas. Roles, tool names/IDs without arguments, usage,
terminal events and metadata do not count as generated output. With echo
enabled, timing is omitted because echoed and generated text cannot generally
be separated reliably. Encoded payloads the Router does not decode and
unrecognized native formats have no output timing or usage observations.

## P/D dispatch

`stage_requests{stage}` counts current work and
`stage_duration_seconds{stage}` observes time until work finishes or is
abandoned. `preprocess` covers admitted HTTP request preparation.
`route` covers selection, including routing input RPCs and a deferred decode
re-selection. Program selection is measured once through warm/cold selection,
excluding waits for Program scheduler dispatch and Prefill permits.
`prefill_dispatch` runs through the P control response body.
`decode_dispatch` runs through D response headers (the Program path also
waits for its existing output gate). Parallel P and D scopes overlap; neither
subtracts the other. Prefill inference is not charged to `route`.

`pd_handoff_total{result}` reports HTTP-observable outcomes of a P/D attempt.
A dispatched nonempty transfer envelope and a clean supported D response
provide `ok` evidence. HTTP client rejection is `rejected`, 408/504 or a known
transport deadline is `timeout`, and other known transport, status or
protocol errors are `failed`. Cancellation alone is not handoff evidence.
Non-terminal Responses JSON from either worker is not success evidence.
A `response.completed` event whose inner Responses status is `queued` or
`in_progress` is a protocol failure, not final usage.
A failed or cancelled Responses terminal status from Prefill is failure
evidence, even when Decode returns a successful response to the client.
An observed parallel P/D failure still counts if the client disconnects
before the join completes. If both legs have reported a failure, Prefill
determines the handoff result. An observed SSE failure still counts if the
client drops the body.
An unobservable response (for example encoded SSE or an over-limit observer)
does not imply success or failure. The Router cannot independently confirm
that any physical KV bytes were moved, or measure their transfer time.

`warm_remote_total{result}` reports `hit` only when verified P feedback reports
a positive external cached-token count for an attempted warm read. A candidate
lookup with no entry or an explicit zero external token count is `miss`.
A rejected candidate or an invalidation that removed candidate state is
`invalidated`, including when an available decode source leaves the pool.
Routine expiry cleanup does not emit a source invalidation. Merely having a
candidate, choosing cold for cost or pressure, and receiving no external-read
feedback do not count as a hit.
