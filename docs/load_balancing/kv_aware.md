# KV-aware routing

`kv_aware` routes requests using prefix reuse and worker load. Use the Router's OpenAI API with HTTP or gRPC vLLM workers. The commands below add KV-aware routing to a working vLLM deployment.

## Versions

Pair `vllm-rs` with the same vLLM release as its Python engine. The examples use the `vllm-router` CLI.

| vLLM | Worker setup | Cache reuse support | vLLM Ascend |
| --- | --- | --- | --- |
| 0.30.0 | Automatic discovery for gRPC. Stock HTTP needs [static setup](#static-event-endpoints). | Speculation with zero hash lookahead. | [0.30.0](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.30.0) |
| 0.31.0–0.32.0 | Automatic discovery for HTTP and gRPC. | Speculation with zero hash lookahead. DeepSeek V4.1 bounded replay with the matching layout. | [0.31.0rc1](https://pypi.org/project/vllm-ascend/0.31.0rc1/) and [0.32.0rc1](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.32.0rc1), respectively |
| 0.33.0–0.34.0 | Automatic discovery for HTTP and gRPC. | Speculation with zero or nonzero hash lookahead. DeepSeek V4.1 bounded replay with the matching layout. | Build against the matching vLLM version. |

Use the [model layout reference](#model-layout-reference) to choose a layout for your model. Use one worker interface throughout a pool. For gRPC P/D, specify the worker URLs directly. See [gRPC API compatibility](../backend/grpc.md#api-compatibility) for text, chat and tokenizer requirements.

## Choose a layout configuration

| Deployment | What to supply |
| --- | --- |
| Ordinary single-group full attention with event discovery, the default hash seed, and no sliding window or speculation | Worker URLs. Router derives the single-group layout and checks the hash contract against worker events. |
| Colocated worker that reports its complete layout | Worker URLs. Router discovers the layout and event addresses. |
| Hybrid P/D with worker-reported layouts | Worker URLs. Use [explicit pairs](#pd-worker-pairs) for a mixed P/D pool. |
| Worker with event discovery that needs a layout declaration | A [layout file](#layout-template) for the missing group and hash information. Router discovers the served model, publisher topic and event addresses. |
| Worker without event discovery, such as stock HTTP vLLM 0.30.0 | [Static event options](#static-event-endpoints). Supply a layout if the cache has multiple groups or specialized reuse rules. |

A manual layout describes the worker's cache groups, hashing and reuse rules. Router discovers the served model and event publisher when the worker reports them.

## Configure the workers

### Worker requirements

| Setting | What to configure and why |
| --- | --- |
| Prefix caching | Keep it enabled. Add `--enable-prefix-caching` if needed to turn it on. |
| Hash algorithm | Pass `--prefix-caching-hash-algo sha256_cbor` so Router and vLLM compute the same block keys. |
| Event hashes | Set `VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=0` to publish the full 32-byte hashes. |
| KV events | Enable events through `--kv-events-config` and keep incremental reporting. Router uses live events to track cache changes and replay to recover missed events. |
| HTTP text and chat | KV scoring uses the worker's render endpoint. Pass `--enable-scale-out` to vLLM if required to enable rendering. Simple text completions can use `/tokenize`. If preparation is unavailable, the request still routes using load and keeps its original body. Explicit token ID prompts can be scored directly. |

Worker retries can reuse prepared inputs. If preparation fails, Router sends the original request body and skips cache scoring for that worker.

### Set the event ports

Run this in each worker terminal. The default live port is `5557`. Set `LIVE_PORT` to override it and choose a free `REPLAY_PORT` (the example uses `5558`). Reserve separate port ranges for workers on the same host because vLLM offsets fixed event ports by DP rank. For [P/D](#pd-routing), set each stage's ports first.

On vLLM 0.33–0.34, the worker generates a fresh topic with `instance_topic`. On vLLM 0.30–0.32, run `KV_TOPIC=$(python3 -c 'from uuid import uuid4; print(uuid4().hex)')` before each worker start.

```bash
export VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=0
EVENTS=$(jq -nc --arg live "${LIVE_PORT:-}" --arg replay "${REPLAY_PORT:-5558}" \
  --arg topic "${KV_TOPIC:-}" '
  {enable_kv_cache_events:true,replay_endpoint:("tcp://*:" + $replay)}
  + (if $live == "" then {} else {endpoint:("tcp://*:" + $live)} end)
  + (if $topic == "" then {instance_topic:true} else {topic:$topic} end)')
KV_ARGS=(--prefix-caching-hash-algo sha256_cbor --kv-events-config "$EVENTS")
```

## Deploy

Set `MODEL` to your worker's checkpoint. Run worker and Router commands in separate terminals. The example addresses assume both run on the same host.

In the Router terminal, use `LAYOUT_ARGS=()` when Router can derive or discover the layout. For an explicit layout, use `LAYOUT_ARGS=(--kv-hybrid-layout layout.json)`.

### Colocated prefill and decode

#### HTTP workers

```bash
vllm serve "$MODEL" --host 127.0.0.1 "${KV_ARGS[@]}"
```

```bash
vllm-router --policy kv_aware \
  --worker-urls http://127.0.0.1:8000 "${LAYOUT_ARGS[@]}"
```

#### gRPC workers

| Platform | Worker launcher | Engine options |
| --- | --- | --- |
| GPU | `vllm-rs serve` | Pass model and KV engine flags after `--`. |
| Ascend A2 with vLLM 0.32.0 | `VLLM_USE_RUST_FRONTEND=1 vllm serve` | Use `--grpc-port` for vLLM's Rust inference and control services. |

```bash
# GPU
vllm-rs serve "$MODEL" --host 127.0.0.1 --grpc-port 50051 \
  -- "${KV_ARGS[@]}"
```

```bash
# Ascend A2
VLLM_USE_RUST_FRONTEND=1 vllm serve "$MODEL" --host 127.0.0.1 \
  --grpc-port 50051 "${KV_ARGS[@]}"
```

For gRPC text and chat, Router loads the tokenizer from the request's model path when available locally. Set `VLLM_ROUTER_TOKENIZER` in the Router terminal if that path is unavailable or the request uses a served alias.

```bash
vllm-router --policy kv_aware \
  --worker-urls grpc://127.0.0.1:50051 "${LAYOUT_ARGS[@]}"
```

### P/D routing

These P/D commands use GPU workers and `NixlConnector`. Use the same checkpoint and engine version on both stages. For separate hosts, set `VLLM_NIXL_SIDE_CHANNEL_HOST` to a reachable address on each worker.

#### Set worker ports and transfer parameters

| Setting | Prefill | Decode |
| --- | --- | --- |
| Worker HTTP port | `8000` | `8001` |
| Worker gRPC port, if used | `50051` | `50052` |
| NIXL side-channel port | `5600` | `5601` |

Prefill supplies the KV cache and Decode reads it. Use the transfer configuration for each stage below. Run the [event setup](#set-the-event-ports) on Prefill. For NIXL Mamba transfers, set `VLLM_SSM_CONV_STATE_LAYOUT=DS` on both stages.

```bash
# Prefill terminal
HTTP_PORT=8000 GRPC_PORT=50051
TRANSFER='{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'
```

```bash
# Decode terminal
HTTP_PORT=8001 GRPC_PORT=50052
TRANSFER='{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
export VLLM_NIXL_SIDE_CHANNEL_PORT=5601
KV_ARGS=()
```

In the Router terminal, set `LAYOUT_ARGS=(--kv-hybrid-layout layout.json)` if a scored worker needs a manual layout. Otherwise use `LAYOUT_ARGS=()`. With HTTP Program scheduling, a NIXL pool can use a hybrid layout for local Prefill scoring and for the first Decode binding. Set `--policy '{"default":"kv_aware","native_decode":"round_robin"}'` for local P scoring, Program D binding and native Decode round robin, and leave the Program remote-read, local-append and automatic-TTL switches off. Supply a verified layout and KV event source for each rank you want to score.

#### HTTP P/D

Run the worker command on Prefill first, then Decode.

```bash
vllm serve "$MODEL" --host 127.0.0.1 --port "$HTTP_PORT" \
  "${KV_ARGS[@]}" --kv-transfer-config "$TRANSFER"
```

```bash
vllm-router --vllm-pd-disaggregation \
  --prefill http://127.0.0.1:8000 --decode http://127.0.0.1:8001 \
  --policy '{"default":"cache_aware","prefill":"kv_aware"}' \
  "${LAYOUT_ARGS[@]}"
```

#### gRPC P/D

Run the GPU worker command on each stage with its own ports and `TRANSFER`. Use the [same tokenizer setup as colocated gRPC](#grpc-workers). Use gRPC worker URLs as keys in a layout file.

```bash
vllm-rs serve "$MODEL" --host 127.0.0.1 --port "$HTTP_PORT" --grpc-port "$GRPC_PORT" \
  -- "${KV_ARGS[@]}" --kv-transfer-config "$TRANSFER"
```

```bash
vllm-router --vllm-pd-disaggregation \
  --prefill grpc://127.0.0.1:50051 --decode grpc://127.0.0.1:50052 \
  --policy '{"default":"cache_aware","prefill":"kv_aware"}' \
  "${LAYOUT_ARGS[@]}"
```

For KV-aware Decode, set `policy.native_decode` to `kv_aware` and run the event setup on Decode with separate ports. Include its layout if needed. HTTP Decode scoring requires explicit prompt token IDs.

#### P/D worker pairs

`--prefill` and `--decode` define a pool of mutually compatible workers. Use `--pd-pair` when one Router serves more than one transfer-compatible group. Supply an entry for each Prefill, using base URLs without DP-rank suffixes.

```bash
--pd-pair 'http://p1:8000=http://d1:8000,http://d2:8000' \
--pd-pair 'http://p2:8000=http://d3:8000'
```

#### Prefill bypass

Sequential NIXL P/D with `kv_aware` Decode can send an eligible text request
with `n=1` directly to Decode. The selected Decode rank must support local
prefill, have verified reusable KV on device, and have no other pending or
active Decode requests in Router. Requests that fail a required check use P→D.
Prompt echo, logprobs, and tool calls in the message history also use P→D.

##### Enable and choose a policy

- `--pd-prefill-bypass` is off by default. Add it to the Router startup command to enable bypass.
- `--pd-prefill-bypass-max-tokens` sets the exclusive limit for uncached tokens for every policy. The default limit is 2,048 when bypass is enabled. A positive value also enables bypass. `0` disables it.

Set `--pd-prefill-bypass-policy` to choose which check allows bypass.

| Policy | Check | Settings and defaults |
| --- | --- | --- |
| `short_suffix` (default) | Decode's uncached fraction is below the limit. | `--pd-prefill-bypass-max-ratio` defaults to `0.7` (70%). |
| `busy_prefill` | The selected Prefill rank reaches its load threshold. | [Set a Prefill load threshold](#configure-prefill-load). It has no default. |
| `short_suffix_or_busy_prefill` | Either check passes. | `--pd-prefill-bypass-max-ratio` defaults to `0.7`. Also set a [Prefill load threshold](#configure-prefill-load). |

For HTTP Program scheduling, enable the bypass on the Program-bound Decode
rank. This example keeps native Decode on round robin and selects Prefill by KV
reuse on each turn.

```bash
--enable-program-scheduling \
--policy '{"default":"round_robin","program":"kv_aware","prefill":"kv_aware","native_decode":"round_robin"}' \
--pd-prefill-bypass --pd-prefill-bypass-policy short_suffix
```

Program checks the selected Decode rank before it waits for a Prefill permit.
A typed refusal continues through Prefill with the same Program admission,
bound Decode rank and remaining queue deadline. Regular turns retain their
Decode binding. Configure each Decode worker to report its own event sources,
layout and supported local-prefill guard, including in static URL pools.

For `short_suffix`, the Prometheus counter
`vllm_router_pd_short_suffix_decisions_total{turn,reason,decode_load}` records
each evaluated request once. Program turns are `first` or `continuation` within
a Program generation (including resumption on an existing generation). Native
requests use `native`. The rank is busy if it has another pending or active
Decode request at the check. To distinguish overlapping gates:

| Reason | Decode load | Interpretation |
| --- | --- | --- |
| `cache_shortfall` | `idle` / `busy` | The verified estimate fails the absolute or relative suffix threshold. A busy rank here failed both checks. |
| `decode_busy` | `busy` | The verified suffix fits, but another request occupies the selected rank. |
| `source_unavailable`, `model_unverified`, `prompt_unavailable`, `estimate_unverified` | `idle` / `busy` | No verified suffix size was available. |
| `accepted`, `worker_refused`, `failed` | `idle` | The router sent the request directly. A typed refusal means the worker's real cache exceeded its prefill limit. |

Other prerequisite or reservation failures retain their own reason label.
The load on an early skip is sampled from the selected rank's routing ledger,
excluding the request's own reservation. Direct dispatch uses the commit-time
load. A retry after a typed refusal does not record a second decision.

##### Configure Prefill load

Choose one threshold for `busy_prefill` or `short_suffix_or_busy_prefill`.
All three load flags are unset by default.

- **Request count.** `--pd-prefill-bypass-p-busy-requests 4` marks the selected Prefill rank busy at four or more other requests.
- **Token ratio.** Set `--pd-prefill-bypass-p-busy-token-ratio` (in `(0, 1]`) with `--pd-prefill-bypass-p-token-capacity` (a positive per-rank token budget). The rank is busy when estimated active Prefill tokens from other requests divided by capacity reaches the threshold.

For example, append these flags to use the token ratio.

```bash
--pd-prefill-bypass \
--pd-prefill-bypass-policy busy_prefill \
--pd-prefill-bypass-p-busy-token-ratio 0.8 \
--pd-prefill-bypass-p-token-capacity 8192
```

The example marks the rank busy at **6,554 active Prefill tokens**. Use the
same per-rank budget for all P workers, such as their `--max-num-batched-tokens`.
Router uses its token estimates after KV credit at admission. When another
active request's work is unknown, the token ratio check fails. The combined
policy can still pass the suffix check.

See [Prefill/decode CLI options](../cli_reference.md#prefilldecode-disaggregation).

##### Fallback and worker contract

The hook runs before Prefill dispatch. On a typed refusal, HTTP re-enters the
Router's internal `route_transparent` method and gRPC re-enters
`route_grpc_prepared`, each once with bypass disabled. The retry reruns P/D
selection and dispatch within the original API request. Ingress middleware
and its concurrency limiter run once. HTTP may render the prompt again,
and gRPC reuses the prepared tokens.

Bypass requires worker-reported KV event sources and
`"nixl_pull_local_prefill": true` in the Decode worker's routing capabilities.
Decode workers configured with `--pd-kv-events` use P→D even if their layout
sets that capability. Decode workers specified by URL can bypass when Router
discovers their event sources and capability from the worker.

Router sends both remote transfer flags as `false` and sets
`kv_transfer_params.max_local_prefill_tokens` to the configured limit minus
one. Before generation, the worker must reject when the actual uncached token
count exceeds this inclusive maximum. A configured limit of 2,048 therefore
sends 2,047 and rejects 2,048 or more. The worker returns HTTP 422 or gRPC
`FAILED_PRECONDITION` before opening the `GenerateStream` response, with
`x-vllm-error-code: local_prefill_limit_exceeded`. Only this refusal triggers
a fresh P/D attempt. Workers without the capability use the usual P/D path.

The Router counter `vllm_router_pd_prefill_bypass_total` counts direct Decode
dispatches by result (`accepted`, `refused`, or `failed`).
`vllm_router_pd_decode_requests_total` counts worker dispatches, including both
Decode calls on a refusal followed by a split. The completed split contributes
one to `vllm_router_pd_requests_total`.

## Layout files

### Layout template

Save the layout as `layout.json` and pass `--kv-hybrid-layout layout.json`. Use your worker's HTTP or gRPC URL as the key.

Add one `ranks` entry per DP rank to score. Use `rank: 0` for one rank. Put the cache groups in `groups` and set `speculative_tokens: 0` when speculation is off. For a manual layout with a single full-attention group, add `"declared_groups": 1` to that rank.

Read `kv cache group sizes` in each worker's startup log. Copy each value to `groups[].block_size` in the printed order. For example, `kv cache group sizes (576, 576, 576, 576)` means groups 0 through 3 each use 576-token blocks.

This Qwen3.5-4B HTTP example uses those four groups and one DP rank. Router discovers the hash block size separately. After starting Router, [check cache reuse](#check-cache-reuse) with your layout.

```json
{
  "http://127.0.0.1:8000": {
    "ranks": [{
      "rank": 0,
      "speculative_tokens": 0,
      "groups": [
        {"kind": "mamba", "block_size": 576, "mamba_cache_mode": "align"},
        {"kind": "mamba", "block_size": 576, "mamba_cache_mode": "align"},
        {"kind": "mamba", "block_size": 576, "mamba_cache_mode": "align"},
        {"kind": "full_attention", "block_size": 576}
      ]
    }]
  }
}
```

For a manual layout, add only the fields the deployment needs.

- `hash_block_size` (tokens) when Router cannot discover it. HTTP event discovery can read it from worker metrics.
- `partial_hash_hits: true` when the worker can reuse prefixes at boundaries inside a cache block.
- `hash_seed` (string) when the worker uses a custom `PYTHONHASHSEED`. Use the same value.

### Model layout reference

Expand the profile for your checkpoint and mode, then replace the object inside `ranks` in the [layout template](#layout-template). The array order defines the group IDs. Keep every group, including scratch groups. Use the block sizes from your worker's startup log and the actual group settings for your deployment.

- GPU Qwen3.5-4B, Qwen3.6-27B and Qwen3.8-27B without speculation use the four groups in the layout template.
- The shared Ascend Qwen example shows 896-token blocks. Replace them with the sizes reported by your worker, such as 640 for Qwen3.5-4B.
- Set `hash_block_size` to your worker's actual value when Router cannot discover it.

<details>
<summary>GPU · Qwen3.8-27B with MTP and one hash lookahead token</summary>

```json
{
  "rank": 0,
  "hash_block_size": 16,
  "speculative_tokens": 3,
  "hash_lookahead_tokens": 1,
  "partial_hash_hits": true,
  "groups": [
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "full_attention", "block_size": 832}
  ]
}
```

</details>

<details>
<summary>GPU · Qwen3.8-27B with DSpark</summary>

```json
{
  "rank": 0,
  "hash_block_size": 16,
  "speculative_tokens": 8,
  "hash_lookahead_tokens": 0,
  "tail_drop_groups": [],
  "groups": [
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 832, "mamba_cache_mode": "align"},
    {"kind": "full_attention", "block_size": 832},
    {"kind": "full_attention", "block_size": 832},
    {"kind": "full_attention", "block_size": 832},
    {"kind": "full_attention", "block_size": 832},
    {"kind": "sliding_window", "block_size": 832, "sliding_window": 2048}
  ]
}
```

</details>

<details>
<summary>GPU · Qwen3.8-Flash-Next-FP8 (Qwen4Exp QSA)</summary>

```json
{
  "rank": 0,
  "hash_block_size": 1600,
  "speculative_tokens": 0,
  "groups": [
    {"kind": "mamba", "block_size": 1600, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 1600, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 1600, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 1600, "mamba_cache_mode": "align"},
    {"kind": "scratch", "block_size": 4, "tokens_per_state": "1"},
    {"kind": "mla_attention", "block_size": 1600, "cache_role": "sparse", "tokens_per_state": "4"}
  ]
}
```

</details>

<details>
<summary>GPU · HY4 Flash</summary>

Use vLLM `0.34.1rc0` or later over HTTP with `tencent/Hy4-flash-FP8` (FP8) or `tencent/Hy4-flash` (BF16).

```json
{
  "rank": 0,
  "hash_block_size": 256,
  "speculative_tokens": 0,
  "groups": [
    {"kind": "mla_attention", "block_size": 256, "cache_role": "indexer", "tokens_per_state": "4"},
    {"kind": "scratch", "block_size": 4, "tokens_per_state": "1"},
    {"kind": "sliding_window_mla", "block_size": 256, "sliding_window": 512},
    {"kind": "sliding_window_mla", "block_size": 256, "sliding_window": 512}
  ]
}
```

- For colocated FP8 with five DFly tokens, set `speculative_tokens` to `5`, `hash_lookahead_tokens` to `0` (also required for single-image HTTP chat Prefill scoring), `tail_drop_groups` to `[]`, and `groups[1].block_size` to `16`.
- For NIXL P/D, use the Prefill worker URL and leave DFly disabled.

</details>

<details>
<summary>GPU · DeepSeek-V4-Flash-0731</summary>

```json
{
  "rank": 0,
  "hash_block_size": 4,
  "speculative_tokens": 0,
  "groups": [
    {"kind": "sliding_window_mla", "block_size": 64, "sliding_window": 128},
    {"kind": "sliding_window_mla", "block_size": 64, "sliding_window": 128},
    {"kind": "mla_attention", "block_size": 256, "cache_role": "sparse", "tokens_per_state": "4"},
    {"kind": "sliding_window_mla", "block_size": 4, "sliding_window": 8},
    {"kind": "sliding_window_mla", "block_size": 8, "sliding_window": 128}
  ]
}
```

</details>

<details>
<summary>GPU · DeepSeek-V4-Pro</summary>

```json
{
  "rank": 0,
  "hash_block_size": 4,
  "speculative_tokens": 0,
  "groups": [
    {"kind": "sliding_window_mla", "block_size": 64, "sliding_window": 128},
    {"kind": "sliding_window_mla", "block_size": 64, "sliding_window": 128},
    {"kind": "mla_attention", "block_size": 256, "cache_role": "sparse", "tokens_per_state": "128"},
    {"kind": "sliding_window_mla", "block_size": 8, "sliding_window": 128},
    {"kind": "sliding_window_mla", "block_size": 4, "sliding_window": 8}
  ]
}
```

</details>

<details>
<summary>GPU · DeepSeek-V4.1-Flash (1017) with bounded replay</summary>

```json
{
  "rank": 0,
  "hash_block_size": 128,
  "speculative_tokens": 0,
  "groups": [
    {"kind": "sliding_window_mla", "block_size": 32, "sliding_window": 128, "prefix_replay_tokens": 128},
    {"kind": "sliding_window_mla", "block_size": 32, "sliding_window": 128, "prefix_replay_tokens": 128},
    {"kind": "sliding_window_mla", "block_size": 32, "sliding_window": 128, "prefix_replay_tokens": 128},
    {"kind": "sliding_window_mla", "block_size": 32, "sliding_window": 128, "prefix_replay_tokens": 128},
    {"kind": "sliding_window_mla", "block_size": 32, "sliding_window": 128, "prefix_replay_tokens": 128},
    {"kind": "mla_attention", "block_size": 128, "cache_role": "sparse", "tokens_per_state": "2"},
    {"kind": "scratch", "block_size": 8, "tokens_per_state": "1"}
  ]
}
```

</details>

<details>
<summary>Ascend A2 · Qwen3-4B, manual full-attention layout</summary>

```json
{
  "rank": 0,
  "hash_block_size": 128,
  "speculative_tokens": 0,
  "declared_groups": 1,
  "groups": [
    {"kind": "full_attention", "block_size": 128}
  ]
}
```

</details>

<details>
<summary>Ascend A2 · Qwen3.5-4B, Qwen3.6-27B W8A8 and Qwen3.8-27B W8A8</summary>

```json
{
  "rank": 0,
  "hash_block_size": 896,
  "speculative_tokens": 0,
  "groups": [
    {"kind": "full_attention", "block_size": 896},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"}
  ]
}
```

</details>

<details>
<summary>Ascend A2 · Qwen3.5-4B with DSpark</summary>

```json
{
  "rank": 0,
  "hash_block_size": 640,
  "speculative_tokens": 8,
  "hash_lookahead_tokens": 0,
  "tail_drop_groups": [],
  "groups": [
    {"kind": "full_attention", "block_size": 640},
    {"kind": "full_attention", "block_size": 640},
    {"kind": "sliding_window", "block_size": 640, "sliding_window": 2048},
    {"kind": "mamba", "block_size": 640, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 640, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 640, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 640, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 640, "mamba_cache_mode": "align"}
  ]
}
```

</details>

<details>
<summary>Ascend A2 · Qwen3.8-27B BF16 with DSpark</summary>

```json
{
  "rank": 0,
  "hash_block_size": 896,
  "speculative_tokens": 8,
  "hash_lookahead_tokens": 0,
  "tail_drop_groups": [],
  "groups": [
    {"kind": "full_attention", "block_size": 896},
    {"kind": "full_attention", "block_size": 896},
    {"kind": "full_attention", "block_size": 896},
    {"kind": "full_attention", "block_size": 896},
    {"kind": "sliding_window", "block_size": 896, "sliding_window": 2048},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"},
    {"kind": "mamba", "block_size": 896, "mamba_cache_mode": "align"}
  ]
}
```

</details>

<details>
<summary>Ascend A2 · Qwen3.8-Flash-Next W4A8 (Qwen4Exp) with MTP</summary>

```json
{
  "rank": 0,
  "hash_block_size": 1664,
  "speculative_tokens": 3,
  "hash_lookahead_tokens": 0,
  "tail_drop_groups": [],
  "groups": [
    {"kind": "scratch", "block_size": 8, "tokens_per_state": "1"},
    {"kind": "full_attention", "block_size": 1664, "tokens_per_state": "1"},
    {"kind": "mamba", "block_size": 1664, "mamba_cache_mode": "align", "tokens_per_state": "-1"},
    {"kind": "mamba", "block_size": 1664, "mamba_cache_mode": "align", "tokens_per_state": "-1"},
    {"kind": "mamba", "block_size": 1664, "mamba_cache_mode": "align", "tokens_per_state": "-1"},
    {"kind": "mamba", "block_size": 1664, "mamba_cache_mode": "align", "tokens_per_state": "-1"},
    {"kind": "mamba", "block_size": 1664, "mamba_cache_mode": "align", "tokens_per_state": "-1"}
  ]
}
```

</details>

<details>
<summary>Ascend A2 · DeepSeek-V4-Flash-0731 W8A8</summary>

```json
{
  "rank": 0,
  "hash_block_size": 8,
  "speculative_tokens": 0,
  "groups": [
    {"kind": "mla_attention", "block_size": 512, "cache_role": "sparse", "tokens_per_state": "4"},
    {"kind": "mla_attention", "block_size": 16384, "cache_role": "sparse", "tokens_per_state": "128"},
    {"kind": "sliding_window_mla", "block_size": 128, "sliding_window": 128, "tokens_per_state": "1"},
    {"kind": "sliding_window_mla", "block_size": 128, "sliding_window": 128, "tokens_per_state": "1"},
    {"kind": "sliding_window_mla", "block_size": 8, "sliding_window": 8, "tokens_per_state": "1"},
    {"kind": "sliding_window_mla", "block_size": 32, "sliding_window": 128, "tokens_per_state": "1"}
  ]
}
```

</details>

<details>
<summary>Ascend A5 · HY4 Flash</summary>

Serve HY4 Flash over HTTP using the image from the [vLLM-Ascend HY4 Flash recipe](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/HY4-Flash.html).

```json
{
  "rank": 0,
  "hash_block_size": 64,
  "speculative_tokens": 0,
  "declared_groups": 1,
  "groups": [
    {"kind": "mla_attention", "block_size": 64, "cache_role": "sparse", "tokens_per_state": "1"}
  ]
}
```

- For colocated DFly with five speculative tokens, set `speculative_tokens` to `5`, `hash_lookahead_tokens` to `0` (also required for single-image HTTP chat Prefill scoring), and `tail_drop_groups` to `[]`.
- For P/D, use the Prefill worker URL and set `--kv-connector mooncake-v2`.

</details>

### MTP and DSpark

Use a [model example](#model-layout-reference) that matches the worker's cache groups. Set the fields below next to `rank` and `groups`, replacing any existing values for those fields. Use the worker's `num_speculative_tokens` for `speculative_tokens`.

Use the worker's actual hash lookahead. For zero lookahead, include `tail_drop_groups` even when it is empty. In P/D, configure each scored rank using the rules for its stage. For Qwen3.8-27B W8A8 on Ascend A2 with gRPC, use the MTP profile.

| Worker and mode | Fields in the `ranks[]` object |
| --- | --- |
| GPU Qwen3.8, MTP with hash lookahead | `"speculative_tokens":3,"hash_lookahead_tokens":1` |
| GPU Qwen3.8, MTP with `disable_lookahead_block_hashes` | `"speculative_tokens":3,"hash_lookahead_tokens":0,"tail_drop_groups":[3]` |
| GPU Qwen3.8, DSpark | `"speculative_tokens":8,"hash_lookahead_tokens":0,"tail_drop_groups":[]` |
| GPU DeepSeek V4 Flash, DSpark | `"speculative_tokens":4,"hash_lookahead_tokens":0,"tail_drop_groups":[]` |
| Ascend A2 Qwen3.5, Qwen3.6, Qwen3.8 W8A8 or Qwen4Exp, MTP | `"speculative_tokens":3,"hash_lookahead_tokens":0,"tail_drop_groups":[]` |
| Ascend A2 Qwen3.5, Qwen3.6 or Qwen3.8 BF16, DSpark | `"speculative_tokens":8,"hash_lookahead_tokens":0,"tail_drop_groups":[]` |
| Ascend A2 DeepSeek V4 Flash, DSpark | `"speculative_tokens":7,"hash_lookahead_tokens":0,"tail_drop_groups":[]` |

For GPU Qwen3.8 MTP, use the four base groups. With zero hash lookahead, replace the rank fields as shown in the table. With DSpark, copy the full DSpark rank object because the groups change.

For Ascend Qwen4Exp with speculation off, use one Full group and four Mamba groups after scratch. In the example, set scratch `block_size` to `4`, remove the last Mamba group, set `speculative_tokens` to `0`, and omit `hash_lookahead_tokens` and `tail_drop_groups`.

## Static event endpoints

Use static event options when a worker cannot report its event sources, such as stock HTTP vLLM 0.30.0. This single-group example uses the default hash seed. Set `KV_TOPIC` to the current worker topic, `SERVED_MODEL` to its served model ID and the block size to its actual value.

```bash
vllm-router --policy kv_aware --worker-urls http://127.0.0.1:8000 \
  --kv-event-source 'http://127.0.0.1:8000=tcp://127.0.0.1:5557' \
  --kv-event-replay-source 'http://127.0.0.1:8000=tcp://127.0.0.1:5558' \
  --kv-event-topic "http://127.0.0.1:8000=$KV_TOPIC" \
  --kv-event-model "$SERVED_MODEL" --kv-event-block-size 16
```

In P/D, use `--pd-kv-events` for the live address. List publishers, replay addresses and topics in DP-rank order. Add a [layout file](#layout-template) only for group or hash rules the Router cannot derive.

## Check cache reuse

The Router estimates placement from the KV events it has applied. The worker reports actual reuse. Requests with an unrecognized adapter, cache salt or extension still route, with no cache credit.

Use an idle pool with one scored worker and a fresh token-ID prompt. Set `SERVED_MODEL` to the ID returned by `/v1/models`. Set `WORKER_HTTP_URL` to the worker's HTTP metrics address, using Prefill for P/D. The default prompt has 129 tokens and fits a full-attention worker with 16-token blocks. Choose `PROMPT_TOKENS` above the cache-hit alignment for your layout and leave room for one output token.

Start Router with `RUST_LOG=info,vllm_router_rs::kv_index=debug`. The Bash example pauses after the warm-up. Wait for the worker's `kv_index live sequence advanced` or `kv_index replay sequence advanced` log entry from the warm-up, then press Enter. The two snapshots show the counters immediately before and after the identical second request.

```bash
(
  set -euo pipefail
  ROUTER_URL=${ROUTER_URL:-http://127.0.0.1:30000}
  ROUTER_METRICS_URL=${ROUTER_METRICS_URL:-http://127.0.0.1:29000}
  WORKER_HTTP_URL=${WORKER_HTTP_URL:-http://127.0.0.1:8000}
  payload=$(jq -nc --arg model "${SERVED_MODEL:?Set SERVED_MODEL first}" \
    --argjson n "${PROMPT_TOKENS:-129}" \
    '{model:$model,prompt:[range(1000;1000+$n)],max_tokens:1,temperature:0}')

  send_prompt() {
    curl -fsS "$ROUTER_URL/v1/completions" \
      -H 'Content-Type: application/json' --data-binary "$payload" >/dev/null
  }

  show_hits() {
    curl -fsS "$ROUTER_METRICS_URL/metrics" | awk '
      $1 == "vllm_router_kv_placement_lookups_total{result=\"hit\"}" { hits += $2 }
      END { print "Router placement hits", hits + 0 }'
    curl -fsS "$WORKER_HTTP_URL/metrics" | awk '
      /^vllm:prefix_cache_hits_total[ {]/ { hits += $2 }
      END { print "Worker cached tokens", hits + 0 }'
  }

  send_prompt
  read -r -p 'Press Enter after Router applies the warm-up events. ' _
  printf 'Before repeat\n'
  show_hits
  send_prompt
  printf 'After repeat\n'
  show_hits
)
```

| Check | Where to look | Success signal |
| --- | --- | --- |
| Router placement | Router `/metrics` on port `29000`. Look for `vllm_router_kv_placement_lookups_total{result="hit"}`. | Increases on the repeat after events arrive. |
| Worker local reuse | Worker `/metrics`. Look for `vllm:prefix_cache_hits_total`. | Increases on the repeat. For P/D, inspect Prefill. |
| P/D transfer | Send a fresh prompt. Compare Decode's `vllm:nixl_bytes_transferred_sum` counter. | Requests that need remote KV complete a read. |

## Router options

Both the Rust and Python launchers accept these options. Configure vLLM workers with the separate [worker options](#worker-requirements).

### Routing and layout

| Option | Value | Default | Purpose |
| --- | --- | --- | --- |
| `--policy` | Policy name | `cache_aware` | Set `kv_aware` for colocated routing or as the default policy for both P/D stages. |
| `--worker-urls` | List of worker URLs | Empty list | Register a colocated pool of HTTP or gRPC workers. |
| `--intra-node-data-parallel-size` | Positive integer | `1` | Number of DP ranks per worker URL for DP-aware routing. |
| `--vllm-pd-disaggregation` | Flag | Off | Enable P/D routing. |
| `--prefill` | `URL [PORT or none]`, repeatable | No workers | Register a Prefill worker with an optional bootstrap port. |
| `--decode` | `URL`, repeatable | No workers | Register a Decode worker. |
| `policy.prefill` | Policy name | Inherits `--policy` | Set `kv_aware` to score Prefill prefix reuse. |
| `policy.native_decode` | Policy name | Inherits `--policy` | Set `kv_aware` to route Decode by context load. Enable Decode KV events to credit cache reuse. |
| `--kv-connector` | `nixl`, `mooncake`, `mooncake-v2`, or `moriio` | `nixl` | Match the connector used by the P/D workers. MoRI-IO requires vLLM ZMQ discovery. Use `mooncake-v2` with vLLM-Ascend `MooncakeConnectorV2` in pull mode. |
| `--vllm-discovery-address` | `HOST:PORT` | Unset | Listen for vLLM ZMQ worker registration when using P/D discovery. Use explicit URLs for gRPC P/D. |
| `--pd-pair` | `PREFILL=DECODE[,DECODE...]`, repeatable | All peers in one compatible pool | Restrict a mixed pool to the declared P/D pairs. Supply one entry per Prefill. |
| `--kv-hybrid-layout` | JSON file path | Unset | Supply cache groups, hashing, and reuse rules when the Router cannot derive them or read them from the worker. |

### Static KV events

Use these options when workers cannot report their event sources. Provide endpoint and topic lists in DP-rank order. See the [static setup example](#static-event-endpoints).

| Option | Value | Default | Purpose |
| --- | --- | --- | --- |
| `--kv-event-source` | `WORKER_URL=ENDPOINT[,ENDPOINT...]`, repeatable | Empty list | Set live ZMQ publisher addresses for colocated workers. |
| `--pd-kv-events` | `WORKER_URL=ENDPOINT[,ENDPOINT...]`, repeatable | Empty list | Set live ZMQ publisher addresses for workers in a stage that uses `kv_aware`. |
| `--kv-event-replay-source` | `WORKER_URL=ENDPOINT[,ENDPOINT...]`, repeatable | Empty list | Set replay addresses for the worker's `--kv-event-source` or `--pd-kv-events` entry. |
| `--kv-event-topic` | `WORKER_URL=TOPIC[,TOPIC...]`, repeatable | Empty list | Supply each static publisher's current event topic. |
| `--kv-event-model` | Served model ID | Unset | Set the model ID for static publishers. Use the ID from the worker's `/v1/models`. |
| `--kv-event-block-size` | Positive integer in tokens | `16` | Set the hash block size for static publishers. Match the worker's hash unit. |

### Scoring and recovery

Transfer credits are fractions of reusable tokens counted as work avoided. `0` ignores reuse from that tier and `1` gives full credit.

| Option | Value | Default | Purpose |
| --- | --- | --- | --- |
| `--router-temperature` | Nonnegative float | `0.0` | Set how strongly colocated and P/D Prefill selection favors lower cost. Zero picks a minimum-cost worker. |
| `--kv-penalty-host` | Float in `[0, 1]` | `0.8` | Set credit for reusable KV in worker-local host memory. |
| `--kv-penalty-external` | Float in `[0, 1]` | `0.6` | Set credit for confirmed external KV. Stock worker events alone cannot establish shared-pool residency. |
| `--kv-penalty-disk` | Float in `[0, 1]` | `0.3` | Set credit for reusable KV on disk. |
| `--kv-aware-session-affinity-ttl-secs` | Integer from `1` to `31536000` seconds | Off | Enable session affinity with an idle expiration. In P/D, apply a soft preference to the session's Decode worker. |
| `--kv-event-strict-recovery` | Flag | Off | After loss of event history, require complete recovery or a worker KV cache clear before restoring cache credit. Requests continue routing by load during recovery. |

### Verification

| Option | Value | Default | Purpose |
| --- | --- | --- | --- |
| `--port` | TCP port | `30000` | Set the Router's inference API port. |
| `--prometheus-host` | Bind address | `127.0.0.1` | Set the Router's metrics listening address. |
| `--prometheus-port` | TCP port | `29000` | Set the port for [Router cache metrics](#check-cache-reuse). |
| `--log-level` | Log level | `info` | Use `debug` to diagnose rejected layouts or event sources. |

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Worker reports reuse and Router stays at zero | Check that the worker publishes events and Router can reach both event ports. For a static source, confirm the model ID and publisher topic. |
| Router rejects the layout | Use `--log-level debug` and inspect `worker-reported KV layout rejected`. Match the JSON to the actual model, rank, groups and speculation settings. |
| Worker reports `Address already in use` | Check HTTP, gRPC, event and connector ports. Reserve separate ranges for DP ranks. |
| Worker restarted | Generate a new publisher topic. Update `--kv-event-topic` for a static source. A Router restart uses the available replay history. |
| Decode has no remote read | Check whether the prompt was already cached on Decode, the connector and role settings, and Decode's transfer log. |
| Mooncake V2 P/D handoff fails for HY4 Flash | Use the vLLM-Ascend HY4 Flash recipe image with `MooncakeConnectorV2` in pull mode on both workers. |
