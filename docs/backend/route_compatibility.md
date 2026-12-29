# Route compatibility

How the router handles each inference route on HTTP workers.
Routing behaviour per policy is in [load_balancing](../load_balancing/README.md).

- **first class**: parsed into a typed request; policies see the request text.
- **transparent**: untyped forward; policies see no request text.
- **unsupported**: not typed; forwarded unchanged by the transparent proxy to
  a worker that serves the path (404 when none does).

| route | regular router | vLLM P/D router | notes |
|---|---|---|---|
| `/generate`, `/inference/v1/generate` | first class | first class | |
| `/v1/chat/completions` | first class | first class | transparent when EPD is configured |
| `/v1/completions`, `/v1/embeddings`, `/rerank`, `/v1/rerank` | first class | first class | See [batched completions](#batched-completions) for P/D restrictions |
| `/v1/responses` | transparent | transparent | get, cancel, delete and list input items also routed |
| `/v1/messages` | first class | transparent | `--backend openai` does not route it, `--backend anthropic` and `--backend trtllm` use the regular router |
| `/v1/messages/count_tokens` | unsupported | unsupported | |
| `/v1/score`, `/score`, `/pooling`, `/classify`, `/v2/embed`, `/v2/rerank` | unsupported | unsupported | |
| `/tokenize`, `/detokenize`, `*/render` | unsupported | unsupported | |
| `/v1/audio/transcriptions`, `/v1/audio/translations` | unsupported | unsupported | multipart bodies |

gRPC pools follow their own route contract, see [gRPC worker backend](grpc.md).

## Batched completions

HTTP P/D counts each prompt and each `prompt_embeds` entry separately. A flat
token ID list counts as one prompt. The HTTP API still requires `prompt`.
For multiple prompts, cached NIXL push keeps P/D. Otherwise Decode computes
each prompt without `kv_transfer_params`. Two cases require a check on Decode.

- MoRI-IO requires `/version` to report vLLM ≥0.32.0 for WRITE or ≥0.33.0 for READ.
- With ZMQ discovery and the default `nixl` setting, `/server_info?config_format=json`
  must identify `NixlConnector`, `NixlPullConnector` or `NixlPushConnector`.
  This endpoint is normally disabled in vLLM.

If a required check fails or is unavailable, including for P2pNccl, the router
returns HTTP 400. Send one prompt per request.

## `/v1/messages`

- The body is passed through unchanged, unknown fields included, to engines
  that serve `/v1/messages` natively (vLLM). There is no translation to chat
  completions; engines without the route return their own 404.
- Errors raised by the regular router use the Anthropic shape
  `{"type":"error","error":{"type":...,"message":...}}`. Worker errors, and
  errors from the P/D router, are passed through unchanged.
- Streaming responses are forwarded as SSE.
- Not supported yet: `x-api-key` auth, and TTFT and usage metrics for
  streaming responses.
