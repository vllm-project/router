# HTTP token counts

The `vllm_router_input_tokens` and `vllm_router_output_tokens` histograms
report the final worker usage for successful HTTP Chat Completions,
Completions and Responses requests. Each reported count contributes one
sample, including zero. Use the `route` label to select an endpoint.

For a completion stream the router requires a usage event with empty
`choices` followed by `[DONE]`. For Responses it accepts a completed
response or a response that reached `max_output_tokens`. It never sums
running usage across deltas. Missing counts are skipped. Responses that still
carry a content encoding such as gzip are excluded from observation.

Program scheduling can request usage for accounting. The router observes
that stream before filtering and records the sample when the downstream
body finishes. Dropping the body with unread frames discards the sample.
The metrics do not request extra usage or change the client response.

Malformed JSON, an upstream error, an `abort` event or a choice ending in
`error` or `abort` discards the sample. The 1 MiB bound applies to the JSON
body or each SSE event, including its line endings.
