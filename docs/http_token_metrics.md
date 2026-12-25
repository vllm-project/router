# HTTP token counts

The `vllm_router_input_tokens` and `vllm_router_output_tokens` histograms
report the final worker usage for successful HTTP Chat Completions,
Completions and Responses requests. Each reported count contributes one
sample, including zero. Use the `route` label to select an endpoint.

For a completion stream the router requires a usage event with empty
`choices` followed by `[DONE]`. For Responses it accepts a completed
response or a response that reached `max_output_tokens`. It never sums
running usage across deltas. Missing counts are skipped.

Program scheduling can request usage for accounting. The router observes
that stream before filtering and records the sample when the downstream
body finishes. Dropping the body with unread frames discards the sample.
The metrics do not request extra usage or
change the client response. Without a final report, a request contributes
no samples. Observation stops on malformed JSON, an upstream error,
or a JSON body or SSE event larger than 1 MiB.
