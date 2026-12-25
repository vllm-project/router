# gRPC Worker Backend

`grpc://` workers speak vLLM's Rust `Inference.GenerateStream` API through
the [`vllm-proto` bindings](https://github.com/vllm-project/vllm/tree/d1f09404cf1272932d6f2f8f00c2404b68b3a709/rust/proto).
HTTP `http://` workers stay a transparent reverse proxy of OpenAI requests.

The current gRPC wire sends router-produced `token_ids`:

1. The router receives HTTP `/v1/chat/completions`.
2. `vllm-chat` and `vllm-tokenizer` render and tokenize the chat request.
3. The router selects a worker.
4. The router sends `GenerateRequest { prompt: TokenIds, ... }`.
5. Returned token IDs/text are adapted back into OpenAI JSON or SSE.

This is the current backend contract, not a policy that gRPC can never support
text prompts or richer payloads.

## API Compatibility

Support status of the OpenAI HTTP surface when the worker pool is `grpc://`:

| API | Status | Behavior |
|---|---|---|
| `/v1/chat/completions` | Supported | The router renders the chat template and tokenizes, then sends `TokenIds`. |
| `/v1/completions` | Supported, single prompt | Regular pools accept text or token IDs. Static P/D pools accept token IDs only. See [prompt formats and options](#v1completions-on-a-grpc-pool). |
| `/v1/responses`, `/v1/embeddings`, `/v1/rerank`, `/generate`, `/inference/v1/generate` | Not supported | Rejected with `400` before dispatch, so they are client errors and never reach a worker. |
| `/v1/models`, `/health` | Supported | Answered through the gRPC control/health services. |
| `/health_generate` | Not supported | Returns `501`; use `/health` for gRPC readiness. |

Chat-level gaps (tool calling, `reasoning_effort`, multimodal content) are
listed under [Capability Boundaries](#capability-boundaries).

### `/v1/completions` on a gRPC pool

#### Prompt formats and routing

- **Regular gRPC pools** accept one prompt as a string (`str`), a list of
  token IDs (`list[int]`), or a single-element `list[str]` or
  `list[list[int]]`.
- **Static prefill/decode (P/D) gRPC pools** accept only one token-ID prompt
  as `list[int]`. Text prompts return HTTP `400`.

Batched prompts (more than one entry in `list[str]` or `list[list[int]]`)
return HTTP `400` before tokenization. Preparation produces one request per
prompt sequence, and dispatch currently supports only one sequence.

Token-ID prompts bypass the chat template. The router sends the IDs directly
to the worker. On regular pools, the router tokenizes a text prompt once
with the model tokenizer, using the same encoding caches as chat. L0
applies to text prompts when enabled. L1 prefix reuse also requires
`add_special_tokens: false`. This option defaults to `true` for completions
and `false` for chat.

`prepare_completions` handles text preparation on the regular pool.
`prepare_grpc_completion` handles token-ID preparation and is shared with
the gRPC P/D route, which reads its `token_ids` directly.

Routing honors `session_params.session_id` as it does for chat. Without a
session ID, token-ID prompts have no prefix-cache affinity under
`cache_aware`, which routes them by load alone. Colocated `kv_aware` routing
can score prefix reuse from the prepared token IDs and worker KV events
independently of session affinity.

#### Response format and token IDs

The router reuses the chat pipeline internally and returns a
`text_completion` body or stream chunks with `choices[].text` and a
`cmpl-` ID.

When `return_token_ids` is set, `choices[].token_ids` contains only generated
IDs, including IDs from streaming frames with empty text. The non-streaming
choice also includes `prompt_token_ids`. Streaming includes the separate
`prompt_token_ids` field on the first emitted chunk, matching vLLM HTTP.
Chat responses never include `choices[].token_ids`.

#### Logprobs and echo

Regular gRPC pools support `logprobs`, `prompt_logprobs`, `logprob_token_ids`,
`return_tokens_as_token_ids`, and `echo`, including `echo` with
`max_tokens: 0`. The gRPC P/D route rejects logprobs and echo with HTTP
`400`.

**Request options**

- `logprobs` accepts an unsigned count from 0 through 20. The router caps
  the count at 20. vLLM uses the server's `--max-logprobs` setting, which
  defaults to 20. For `logprobs`, vLLM accepts `-1` to request all tokens.
  The router fails to parse that value and returns HTTP `422`.
- `prompt_logprobs` can be requested explicitly and is implied by `echo`
  together with `logprobs`. A value of `-1` requests all candidates at each
  prompt position.
- Streaming prompt logprobs require both `logprobs` and `echo`. The only
  accepted explicit `prompt_logprobs` value for streaming is `0`, which
  returns each prompt token's own logprob with no extra candidates.
  Values above 0 and `-1` return HTTP `400`, as in vLLM.
  vLLM also allows `prompt_logprobs: 0` in a stream without `echo`.
- `return_tokens_as_token_ids` renders logprob token text as `token_id:<id>`
  instead of decoded text.

The router maps these options to protobuf `ResponseOptions`. It uses
`output_logprobs` with either a top-N or `logprob_token_ids` candidate
selection, and `prompt_logprobs` with its prompt candidate selection.

**Response fields**

- The router builds OpenAI `logprobs` for each sequence with `tokens`,
  `token_logprobs`, `top_logprobs`, and `text_offset`. It clamps `-inf` to
  `-9999` and represents the first prompt position as `null`. With
  `logprob_token_ids`, a sampled token outside the selection still has a
  scalar logprob and is omitted from `top_logprobs`.
- In non-streaming responses, an explicit `prompt_logprobs` request fills
  `choices[].prompt_logprobs` independently of `logprobs` and `echo`,
  matching vLLM. The array has one entry per prompt position. The first
  entry is `null`, and each later entry maps token IDs to
  `{logprob, rank, decoded_token}`.
- With `echo`, the response prefixes the prompt text and shifts
  `text_offset` accordingly. If the request also includes `logprobs`,
  prompt entries precede generated entries in `choices[].logprobs`. With
  `echo` and no `logprobs` request, `choices[].logprobs` stays `null`.
  Without `echo`, it contains only generated entries, with offsets relative
  to the generated text.
- With `echo` and `max_tokens: 0`, the router returns only the prompt and
  discards the one token the engine generates. The router reports empty
  `token_ids` and 0 completion tokens. vLLM HTTP reports the hidden
  generated token and counts it as 1 completion token.

P/D decode already shares the regular pool's response code, including
per-sequence logprob accumulation. Enabling logprobs and echo for P/D
requires passing the completion options through P/D preparation and
removing the current guard.

#### Rejected inputs

The router returns HTTP `400` for `suffix`, `best_of`, `n > 1`,
`json_schema`, `return_hidden_states`, and `documents`, which the chat
request shape cannot express. Negative prompt IDs and unknown passthrough
keys also return HTTP `400`.

## Worker authentication

The router's `grpc://` transport uses plaintext h2c. To send a bearer token to
a configured gRPC worker or authentication proxy, set both `--api-key` and
`--allow-plaintext-grpc-worker-auth`. By default, gRPC worker calls carry no
shared credential. Use the opt-in on a trusted link or behind transport protection.

With the opt-in, health, inference and control RPCs use the configured key for
startup-configured gRPC transports and their DP ranks. P/D also uses the
selected credential for its separate `Control.Abort` cancellation RPC.
Regular request cancellation drops the inference stream.
Other registered addresses, including IGW registrations, receive no shared
credential. An opted-in gRPC pool rejects empty keys, trailing spaces and
bytes outside printable ASCII before probing workers.

## Pool Behavior

A worker pool is all HTTP or all gRPC. Mixed schemes fail during startup or
`add_worker`. `grpc://host:port` is rewritten to h2c `http://host:port` for
tonic, but still calls the gRPC port, not the OpenAI HTTP port.

Worker liveness on `grpc://` uses `grpc.health.v1` Check with an empty service
name. `--health-check-endpoint` only applies to HTTP workers. The router runs
that check in the background and remembers the result. A Rust gRPC worker does
not log this RPC. A quiet worker log during these probes is normal.

Two curls are usable, and they check different things. With the ports from the
start example below, the router is `30000` and the worker HTTP port is `8000`.

The router reports the stored health flag. This request does not call the
worker, so it adds nothing to the worker log:

```bash
curl -sS http://127.0.0.1:30000/health
```

A healthy pool prints `All servers healthy`. The status is 200. To print the
status code itself:

```bash
curl -sS -o /dev/null -w "%{http_code}\n" http://127.0.0.1:30000/health
```

The worker's own HTTP server answers a separate `/health` on `--port`. The
router does not use this URL for a `grpc://` worker. A healthy response is
status 200 with an empty body, so a plain curl prints nothing. Print the status
code to see it:

```bash
curl -sS -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8000/health
```

That prints `200`. It does not mean `grpc.health.v1` is serving. The gRPC port
does not speak HTTP, so curl against `--grpc-port` is not a health check. Probe
the port the router actually uses:

```bash
grpc_health_probe -addr=127.0.0.1:50051
```

A healthy worker prints `status: SERVING` and the command exits 0. This is the
same `grpc.health.v1` Check the router runs, not a copy of the stored flag.
The flag flips only after `--health-success-threshold` consecutive successes
(default 2) or `--health-failure-threshold` consecutive failures (default 3).
While a worker is failing or recovering, a one-off probe can print `SERVING`
while router `/health` is still 503, or fail while `/health` is still 200.
This RPC is not written to the worker log either. `/health_generate` on a gRPC
pool returns `501`.

## Request Preparation

`TokenizerCache` in `src/backend/preprocess.rs` caches loaded `vllm-chat` and
`vllm-tokenizer` objects per model key. The load key is a valid local
`VLLM_ROUTER_TOKENIZER`, then `VLLM_ROUTER_MODEL`, then the request `model`.
The request `model` remains the protobuf model name sent to the worker.

The lowering in `src/backend/vllm_frontend.rs` tracks vLLM 0.29's private
`prepare_chat_request` conversion. Replace the local adapter if vLLM exposes a
public frontend-only lowering API.

Omitted temperature is resolved from the loaded model's `generation_config.json`
and then falls back to OpenAI's `1.0`; protobuf omission is not used because
vLLM 0.29 gRPC rewrites it to greedy `0.0`. When hidden stop strings/tokens are
configured, the router requests worker text so exact character trimming is
preserved.

## Optional L0 encoding cache

L0 is off by default. Enable it for gRPC chat requests:

```bash
VLLM_ROUTER_L0_CACHE=1 vllm-router --worker-urls grpc://127.0.0.1:50051
```

| Environment variable | Default | Meaning |
|---|---:|---|
| `VLLM_ROUTER_L0_CACHE` | `0` | Enable with `1` or `true`; disable with `0` or `false` |
| `VLLM_ROUTER_L0_MAX_ENTRIES` | `10000` | Entry limit across models |
| `VLLM_ROUTER_L0_MAX_BYTES` | `67108864` | Estimated byte limit across models |
| `VLLM_ROUTER_L0_MAX_ENTRY_BYTES` | `1048576` | Per-entry byte limit |

Settings are read at startup for gRPC and initially empty worker pools.
Nonempty HTTP pools skip them. Limits must be positive, with the per-entry
limit no larger than the total. Byte estimates are not RSS bounds.

Keys include rendered text, tokenizer instance, `add_special_tokens` and
`cache_salt`. Only successful deterministic encodings are cached; unknown
configurations and `Prompt::TokenIds` bypass L0. Model assets must stay fixed
during loading; restart the router to reload them. Rendering and validation
still run per request, and retries reuse `PreparedRequest`.

L0 shares the existing LRU and `vllm_tokenizer_cache_*` metrics. Rust callers
can use `EngineFrontend::with_tokenizer_cache(timeout, config)`. See the
[benchmark guide](../benchmarks/grpc_frontend_l0.md) for measurement details.

## Optional L1 prefix encoding cache

L1 reuses token IDs for the longest previously seen prefix of a rendered
prompt, so a growing conversation only encodes its new turns. It caches
router-side tokenizer output and is unrelated to the worker's KV prefix cache
(`enable_prefix_caching`). It is off by default:

```bash
VLLM_ROUTER_L1_CACHE=1 vllm-router --worker-urls grpc://127.0.0.1:50051
```

| Environment variable | Default | Meaning |
|---|---:|---|
| `VLLM_ROUTER_L1_CACHE` | `0` | Enable with `1` or `true` |
| `VLLM_ROUTER_L1_MAX_BYTES` | `268435456` | Estimated heap byte limit across models (contents and containers) |
| `VLLM_ROUTER_L1_MAX_NODES` | `65536` | Tree node limit across models |
| `VLLM_ROUTER_L1_MAX_INSERT_BYTES` | `33554432` | Bytes one request may add (at most the total) |
| `VLLM_ROUTER_L1_MAX_INSERT_SEGMENTS` | `4096` | Boundary segments one request may add |
| `VLLM_ROUTER_L1_HASH_STRATEGY` | `first_last_64` | Child-key hashing strategy: `first_last_64` or `full` |
| `VLLM_ROUTER_L1_VERIFY` | `0` | Also run a full encode and compare (debugging) |

`first_last_64` is the default because it avoids hashing an entire long
segment on the common path. Use `VLLM_ROUTER_L1_HASH_STRATEGY=full` when a
workload is likely to create many long sibling segments with the same length,
same first 64 bytes, and same last 64 bytes, for example fixed-size templated
inputs whose middle changes but whose head and tail are identical.

How it works:

- **Boundaries.** Tokenizers split input on added tokens before normalizing
  and pre-tokenizing. A prefix that ends right after a *boundary* added token
  therefore encodes the same alone as inside the full prompt. Cut positions
  come from an automaton over all added tokens that matches like the
  tokenizer (leftmost-longest). Boundary tokens have no `lstrip`/`rstrip`/
  `single_word` flags and no edge whitespace, and no longer added token
  contains them before its end. If any added token is `single_word`, a
  boundary must not end in a Unicode `\w` character (letters, digits,
  combining marks, `_`), the same test Hugging Face uses to accept a
  `single_word` match. `normalized` tokens qualify only when the
  normalizer is a no-op and they cannot overlap non-normalized tokens
  (otherwise fastokens and Hugging Face split differently, and stricter rules
  apply). For Qwen these are `<|im_start|>`, `<|im_end|>`, `<tool_call>`,
  `<think>` and the other added tokens. At load, each candidate is probed by
  comparing split and full encodes; failures are dropped. Rejected tokens are
  logged with their reason at debug level.
- **Tree.** A radix tree over rendered text, one namespace per model instance
  and `cache_salt`. Edges end at boundaries and store their token IDs and the
  offsets of inner boundaries, so a lookup can stop inside an edge: editing
  message `k` still reuses messages before it. Text after the last boundary
  (usually the generation prompt) is not cached.
- **Encode.** IDs for the matched prefix are copied from the tree. The rest
  is encoded in one call, and its new boundary segments are inserted as one
  edge. Lookups take a read lock. Inserts take a write lock and evict
  least-recently-used leaves until both limits hold again. The byte estimate
  counts node contents plus the tree's container capacity.

L1 runs after L0 when both are enabled. It is skipped for
`add_special_tokens=true`, `Prompt::TokenIds`, tiktoken/tekken tokenizers, and
`tokenizer.json` files with BPE dropout, truncation, padding or Metaspace
`prepend_scheme: first`. With `VLLM_ROUTER_L1_VERIFY=1`, a mismatch logs an
error, returns the full encode and disables L1 for that model.

Metrics: `vllm_tokenizer_l1_{lookups,hits,cached_tokens,encoded_tokens,evictions,verify_mismatches}_total`
and the `vllm_tokenizer_l1_{nodes,bytes}` gauges.
`vllm_tokenizer_l1_bypasses_total{reason}` counts prompts on an L1-enabled
model that skipped the tree: `token_ids` (e.g. Harmony), `add_special_tokens`,
`no_boundary`, or `disabled` after a verify mismatch. A model that cannot use
L1 at all logs `L1 disabled for this model` with the reason at load. With an
HTTP worker pool the router does not tokenize, so `VLLM_ROUTER_L0_CACHE` and
`VLLM_ROUTER_L1_CACHE` are ignored with a warning at startup. With
`VLLM_ROUTER_STAGES=1`, `x-router-stages` reports `encode_cached_tokens`.
Rust callers can use `EngineFrontend::with_encoding_caches(timeout, l0, l1)`.
See the [L1 benchmark guide](../benchmarks/grpc_frontend_l1.md).

Future work: multimodal placeholders (this path is text-only), tiktoken and
tekken tokenizers, boundaries inside long messages, and HTTP worker pools.

## Capability Boundaries

Reasoning/tool history, tool definitions, tool choice, template kwargs,
documents, and response format are preserved while rendering.

Active tool calling and `reasoning_effort` currently return 400 on the gRPC
path. vLLM HTTP works because its OpenAI server owns the model-specific
tool-call parser and response shaping. The current vLLM gRPC/proto path does
not expose structured tool-call output from `GenerateStream`, so returning raw
text as `content` would silently violate OpenAI tool/reasoning semantics.
Full support needs vLLM gRPC/proto support for structured tool-call output, or
an equivalent parser/response adapter in this router.

Multimodal content also currently returns 400 on the gRPC path. The proto has
`GenerateRequest.media`, but the router does not yet populate it from OpenAI
chat content. Supporting it requires mapping OpenAI image/media parts into the
proto media fields and adding parity tests against vLLM HTTP behavior.

## P/D Disaggregation

`--vllm-pd-disaggregation` accepts all-`grpc://` prefill and decode pools.
Both P and D use `GenerateStream` even when prefill progress is disabled.
P generates one token. Both requests carry the connector's JSON in
`GenerateRequest.kv.kv_transfer_params`.
When D needs P's `FinishInfo.kv_transfer_params` or routing can change D
after prefill, the router waits for P. With a final D placement, NIXL push
can overlap both stages using P's cached identity. Static Mooncake V1 pools
can do the same using P's bootstrap metadata and the shared transfer ID.
Mooncake V2 still requires P's handoff.

**P/D workers must run vLLM ≥ 0.30.0.** v0.29.x passes integer connector
fields such as ports to the engine as floats, so every decode finishes
`abort` with no tokens. Those workers still pass the gRPC health probe.
At startup the router reads each gRPC P/D worker's `engine_version` and
warns when it is older than 0.30.0. Colocated gRPC serving works on v0.29.

A P or D leg that finishes `abort` fails the request. A streaming decode that
fails after its stream opened still counts as a decode error. When a leg is
dropped before it finishes, for example on client disconnect or a failed
sibling leg, the router sends that worker `Control.Abort` for the engine
request id, and repeats it once shortly after if the worker had not yet
answered the RPC.

The info endpoints behave as in colocated gRPC mode: `/v1/models`,
`/get_model_info`, and `/get_server_info` are answered from the first prefill
worker's gRPC control service, and `/health_generate` returns `501`.
`/flush_cache` also returns `501`, because vLLM's gRPC control service has no
cache reset. `power_of_two` uses the router's own in-flight counts, since
`grpc://` workers serve no HTTP `/get_load`.

`--prefill-policy kv_aware` and `cache_aware` score the token ids the router
sends P, so gRPC P/D needs no HTTP `/tokenize`. KV event sources come from
each prefill's `Control.GetKvEventSources`, or from
`--pd-kv-events grpc://prefill:50051=tcp://prefill:5557` when the worker does
not report them.

See [KV-aware P/D routing](../load_balancing/kv_aware.md#pd-routing) for layout setup.

## Backend Modules

| File | Role |
|---|---|
| `src/backend/mod.rs` | Shared backend exports and `pb` aliases for `vllm-proto` |
| `src/backend/detect.rs` | Scheme detection, pool-kind locking, DP rank stripping, tonic URI conversion |
| `src/backend/frontend.rs` | `EngineFrontend`: `prepare(chat)`, `prepare_completions(completion)`, `prepare_token_ids(chat, ids)` (token-id-only path, used by the gRPC P/D route), and `dispatch` |
| `src/backend/health.rs` | gRPC health checks for startup and worker probes |
| `src/backend/preprocess.rs` | Tokenizer/model cache and chat render/encode |
| `src/backend/vllm_frontend.rs` | Adapter around `vllm-chat`, `vllm-tokenizer`, and `vllm-text` |
| `src/backend/convert.rs` | OpenAI request fields to `GenerateRequest`; `prepare_grpc_completion` lowers `/v1/completions` onto the chat shape (token ids only, shared with the gRPC P/D route); `prepare_grpc_completion_prompts` is the regular-pool text lower, used only by `EngineFrontend::prepare_completions` |
| `src/backend/grpc.rs` | Cached tonic `InferenceClient` and `GenerateStream` |
| `src/backend/openai.rs` | Proto chunks to OpenAI JSON/SSE for clients |

`engine_ms` is a first-output residual diagnostic, not direct EngineCore
telemetry. Compare it only when the first-output boundary is equivalent across
paths.

## Starting vLLM 0.29

In vLLM 0.29, `vllm-rs` is a binary inside the Python wheel next to the
package. This router does not vendor or Cargo-depend on that binary.

Two entrypoints are easy to mix up:

| Start command | What runs | `--grpc-port` |
|---|---|---|
| `VLLM_USE_RUST_FRONTEND=1 vllm serve ...` | `vllm-rs frontend` for OpenAI HTTP | Not available |
| `vllm-rs serve MODEL --grpc-port ...` | Rust serve mode with HTTP and Inference gRPC | This is the `grpc://` worker |

Locate the wheel binary:

```bash
./scripts/backend/check_vllm_rs.sh
# then: export VLLM_RS=...
```

Start a gRPC worker and router:

```bash
"$VLLM_RS" serve "$MODEL" \
  --host 127.0.0.1 \
  --port 8000 \
  --grpc-port 50051 \
  --tensor-parallel-size 1 \
  --max-model-len 8192 \
  --max-num-seqs 16 \
  --enable-prefix-caching

vllm-router \
  --host 127.0.0.1 \
  --port 30000 \
  --worker-urls grpc://127.0.0.1:50051
```

If the wheel has no `vllm-rs`, build it in a separate vLLM checkout and set
`VLLM_RS=/path/to/vllm-rs`. Prefer the same vLLM release line as the installed
Python EngineCore package.

Launch helpers for python HTTP, rust HTTP, and rust gRPC are in
[`scripts/backend`](../../scripts/backend). The prefix-KV benchmark client is
[`benches/backend/bench_prefix_kvhit.py`](../../benches/backend/bench_prefix_kvhit.py).

## Tests

Always-on tests:

```bash
cargo test --features cpu,ready --test grpc_vs_http_e2e
cargo test --features cpu,ready --lib backend::
python3 -m unittest tests/python/test_bench_prefix_kvhit.py
```

Optional tokenizer parity check, skipped unless the model dir and Python vLLM
import are available:

```bash
export VLLM_ROUTER_MODEL=/path/to/hf-model
cargo test --features cpu,ready --lib vllm_chat_tokenize_matches_python_vllm -- --nocapture
```
