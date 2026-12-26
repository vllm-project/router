# KV-aware routing

`kv_aware` balances worker load with the number of prompt tokens each worker can reuse.
Enable KV events on the workers you want Router to score, then follow the steps for
[colocated serving](#colocated-prefill-and-decode) or [separate prefill and decode (P/D)](#pd-routing).

## Configure the workers

### Worker requirements

| Setting | What to configure |
| --- | --- |
| Prefix caching | Enable prefix caching with `--enable-prefix-caching`. |
| Hash algorithm | Use `--prefix-caching-hash-algo sha256_cbor` so Router and vLLM compute the same block keys. |
| Event hashes | Set `VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=0` to publish the full 32-byte hashes. |
| KV events | Enable events with `--kv-events-config`. Keep incremental reporting and replay enabled so Router can track cache changes and recover missed events. |

Keep worker control ports on a trusted network. The discovery endpoints can expose
cache metadata even when you set `--api-key`.

### Set the event ports

Run this in each worker terminal before every start to generate a fresh topic.
Choose separate port ranges for live events and replay. Each data parallel (DP)
rank adds its index to both ports. With two ranks, the example uses ports
`5557–5558` for live events and `5567–5568` for replay.

```bash
export VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=0
read -r KV_TOPIC < /proc/sys/kernel/random/uuid
KV_EVENTS='{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:5557","replay_endpoint":"tcp://*:5567","topic":"'"$KV_TOPIC"'"}'
```

### Choose a layout configuration

| Worker | Router setup |
| --- | --- |
| Single-group full attention with discoverable KV events, the default hash seed, no sliding window and no speculative decoding | No file needed. Router infers the layout. |
| Worker already reports a compatible layout | No file needed. Router reads the layout from the worker. |
| Other workers, including stock vLLM with hybrid attention or speculative decoding | Add [`--kv-hybrid-layout layout.json`](#manual-configuration) to the Router command. |

For [Mooncake Store](#mooncake-store-events), also configure the Master event stream.

## Deploy

Set `MODEL` to the checkpoint in each worker terminal. Run Router in a separate terminal.
The examples use loopback addresses. For separate hosts, use addresses reachable from Router.
Use one protocol per worker pool. To route across multiple local DP ranks,
set `--intra-node-data-parallel-size` to the number of ranks served by each worker URL.

### Colocated prefill and decode

#### gRPC workers

Choose one launcher. Match `vllm-rs` to your vLLM release (0.30.0 or later).
For `vllm serve --grpc-port`, use vLLM 0.32.0 or later.

```bash
vllm-rs serve "$MODEL" --host 127.0.0.1 --grpc-port 50051 -- \
  --enable-prefix-caching --prefix-caching-hash-algo sha256_cbor --kv-events-config "$KV_EVENTS"
```

```bash
VLLM_USE_RUST_FRONTEND=1 vllm serve "$MODEL" --host 127.0.0.1 --grpc-port 50051 \
  --enable-prefix-caching --prefix-caching-hash-algo sha256_cbor --kv-events-config "$KV_EVENTS"
```

```bash
# Router terminal
vllm-router --policy kv_aware --worker-urls grpc://127.0.0.1:50051
```

For gRPC text and chat, Router loads the tokenizer from the model path in the request. Set `VLLM_ROUTER_TOKENIZER` in the Router terminal if that path is unavailable there or the request uses a served alias. See [gRPC API compatibility](../backend/grpc.md#api-compatibility).

To track prefill progress with the Rust frontend, add `--enable-prefill-progress`
to `vllm serve` or after `--` in `vllm-rs serve` (expected minimum versions
vLLM Router 0.2.0 and vLLM 0.37.0). Without reports, Router keeps its initial estimate.

#### HTTP workers

```bash
# Worker terminal
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 \
  --enable-prefix-caching --prefix-caching-hash-algo sha256_cbor --kv-events-config "$KV_EVENTS"
```

```bash
# Router terminal
vllm-router --policy kv_aware --worker-urls http://127.0.0.1:8000
```

For HTTP vLLM 0.30.0, add [static event endpoints](#static-event-endpoints).
For text and chat, enable the worker's render endpoint with `--enable-scale-out`
if required. Simple completions can use `/tokenize`. Token IDs need no rendering.
If busy workers frequently report `preparation_timeout`, increase
`--prefix-preparation-timeout-ms` from its default of 1000. All workers share
this deadline for each request.

### P/D routing

These examples use GPU workers with `NixlConnector`. Use the same checkpoint and engine version on both stages. For separate hosts, set `VLLM_NIXL_SIDE_CHANNEL_HOST` to a reachable address on each worker. For NIXL Mamba transfers, set `VLLM_SSM_CONV_STATE_LAYOUT=DS` on both workers. For other connectors, see [Router options](#routing-and-layout).

#### Set worker ports and transfer parameters

Set the ports below, then [enable KV events](#set-the-event-ports) on Prefill.
For hybrid attention, keep Program scheduling disabled.

```bash
# Prefill terminal
HTTP_PORT=8000 GRPC_PORT=50051
export VLLM_NIXL_SIDE_CHANNEL_PORT=5600
TRANSFER='{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'
```

```bash
# Decode terminal
HTTP_PORT=8001 GRPC_PORT=50052
export VLLM_NIXL_SIDE_CHANNEL_PORT=5601
TRANSFER='{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
KV_EVENTS='{"enable_kv_cache_events":false}'
```

#### HTTP P/D

```bash
# Run on Prefill first, then on Decode with its own variables.
vllm serve "$MODEL" --host 127.0.0.1 --port "$HTTP_PORT" \
  --enable-prefix-caching --prefix-caching-hash-algo sha256_cbor \
  --kv-events-config "$KV_EVENTS" --kv-transfer-config "$TRANSFER"
```

```bash
# Router terminal
vllm-router --vllm-pd-disaggregation \
  --prefill http://127.0.0.1:8000 --decode http://127.0.0.1:8001 \
  --prefill-policy kv_aware --decode-policy round_robin
```

#### gRPC P/D

Run one of the following commands on each stage with its own ports and transfer settings.
Use the [gRPC tokenizer setup](#grpc-workers). The NIXL example includes a
[manual Prefill layout](#manual-configuration) to specify the worker's prefill backoff.

```bash
vllm-rs serve "$MODEL" --host 127.0.0.1 --port "$HTTP_PORT" --grpc-port "$GRPC_PORT" \
  -- --enable-prefix-caching --prefix-caching-hash-algo sha256_cbor \
  --kv-events-config "$KV_EVENTS" --kv-transfer-config "$TRANSFER"
```

```bash
VLLM_USE_RUST_FRONTEND=1 vllm serve "$MODEL" --host 127.0.0.1 \
  --port "$HTTP_PORT" --grpc-port "$GRPC_PORT" \
  --enable-prefix-caching --prefix-caching-hash-algo sha256_cbor \
  --kv-events-config "$KV_EVENTS" --kv-transfer-config "$TRANSFER"
```

```bash
# Router terminal, NIXL with a manual Prefill layout
vllm-router --vllm-pd-disaggregation \
  --prefill grpc://127.0.0.1:50051 --decode grpc://127.0.0.1:50052 \
  --prefill-policy kv_aware --decode-policy round_robin \
  --kv-hybrid-layout layout.json
```

To use `--decode-policy kv_aware`, run the [event setup](#set-the-event-ports) on Decode with separate event ports. For hybrid attention, include Decode in `layout.json` if using a manual layout. HTTP Decode scoring requires explicit prompt token IDs.

#### P/D worker pairs

When one Router serves multiple transfer-compatible groups, add one `--pd-pair PREFILL=DECODE[,DECODE...]` per Prefill worker. Use base URLs without DP-rank suffixes.

```bash
--pd-pair 'http://p1:8000=http://d1:8000,http://d2:8000' \
--pd-pair 'http://p2:8000=http://d3:8000'
```

#### Prefill bypass

For NIXL pull, use `--decode-policy kv_aware` and choose **one** option below.
Rust and Python use the same flags. Omit `--pd-bypass-policy` to keep bypass off.

| Add to your Router command | Skip Prefill (P) when |
| --- | --- |
| `--pd-bypass-policy short_suffix` | Decode (D) needs to compute less than 70% of the prompt. |
| `--pd-bypass-policy busy_prefill --pd-bypass-p-busy-ratio 0.8` | P uses more than 80% of its batch token budget. |
| `--pd-bypass-policy short_suffix_or_busy_prefill --pd-bypass-p-busy-ratio 0.8` | Either condition holds. |

- **D** must be idle and have a verified cached prefix for a single text request (`n=1`). All policies require an estimate below `2048` uncached tokens (`--pd-bypass-d-max-tokens`). Set `--pd-bypass-d-max-ratio` to change the short-suffix threshold (default `0.7`).
- **P** must report its batch token budget for load checks. If unavailable, `busy_prefill` uses P→D and the combined policy uses only the short-suffix check.

For stock vLLM with single-group full attention, enable [KV events](#set-the-event-ports)
on D with its own ports and topic. No worker patch or middleware is required.
Router sends the full request directly to D without `kv_transfer_params`.
The thresholds apply to Router's estimate. If cached blocks are evicted before
execution, D may recompute the entire prompt. Once Router dispatches to D,
it returns D's result without retrying through P.

Use automatic D event discovery on gRPC from vLLM 0.30.0 and HTTP from 0.31.0.
For HTTP hybrid attention, include D in [`layout.json`](#layout-template)
and let Router discover D's live and replay endpoints.

On **HTTP vLLM 0.30.0**, D has no `/kv_event_sources` endpoint. For single-group
full attention, add these Router flags using D's URL, reachable event ports,
current topic, served model ID and block size.

```bash
--pd-kv-events "$D_URL=tcp://127.0.0.1:5557" \
--kv-event-replay-source "$D_URL=tcp://127.0.0.1:5567" \
--kv-event-topic "$D_URL=$KV_TOPIC" \
--kv-event-model "$SERVED_MODEL" --kv-event-block-size 16
```

Use a fresh topic for each D start and restart Router with the updated topic.
HTTP 0.30.0 cannot report a change of publisher. A live address alone does
not enable bypass. Bypass does not support manual gRPC layouts, static gRPC
event sources, static hybrid event sources, EPD or IGW.

Bypass probes send `--api-key` only to configured worker URLs. For `grpc://`
workers, also set [`--allow-plaintext-grpc-worker-auth`](../backend/grpc.md#worker-authentication).
Use static URLs if probes require authentication.

## Mooncake Store events

1. **Master** — [Enable KV events with raw keys](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/deployment/mooncake-store-deployment-guide.md#kv-cache-event-publisher) on port `5577` (Mooncake Master v0.3.14). Set `--kv_events_backend_id` to the connector's `master_server_address`, for example `mooncake-master:50051`.
2. **Worker** — Set `MOONCAKE_CONFIG_PATH` and `MC_MS_AUTO_DISC=0` for each worker using `MooncakeStoreConnector`.
3. **Router** — Add `--mooncake-store-events tcp://mooncake-master:5577` and `--kv-hybrid-layout layout.json` to your `kv_aware` command.

Add `mooncake_pools` alongside `ranks` in each worker's [layout entry](#layout-template).
This example uses a 16-token chunk with one Store object per chunk.

```json
{
  "mooncake_pools": [{
    "access": {
      "data_master": "mooncake-master:50051",
      "backend_id": "mooncake-master:50051",
      "tenant_id": "default",
      "groups": [{
        "group_idx": 0,
        "chunk_tokens": 16,
        "object_prefixes": ["model@tp_rank:0@pcp0@dcp0@layers:0-24@group:0@"]
      }]
    }
  }]
}
```

Use the exact prefixes from the connector's Store keys, through the `@` before
the hash. Include every shard prefix and an entry for each cacheable group on
hybrid workers. Omit `namespace` for the base model, or set it to the LoRA name.
Set `allow_mixed_media` in `access` only if the connector can restore a chunk
from RAM and disk together.

Router scores only objects it observes being stored. After a
restart, disconnect, or event gap, it rebuilds coverage from new writes.
Router keeps a pool's coverage for 60 seconds after detecting that its last
worker has detached. A pool tracks up to 1,000,000 chunks, subject to the shared
index capacity. When full, Router retains existing entries and skips new ones.

## Manual configuration

Create `layout.json` with one entry per worker URL and pass
`--kv-hybrid-layout layout.json` to Router. For P/D, include each worker using
`kv_aware`. If Router cannot discover the event addresses, also supply
[static event endpoints](#static-event-endpoints).

### Layout template

Use the worker URL as the key. For P/D, omit the `@rank` suffix.
Add one `ranks` entry per DP rank, using `0` for a single rank.
Copy the `kv cache group sizes` from the
worker's startup log into `groups[].block_size` in the same order.

This HTTP example uses Qwen3.5-4B with four 576-token groups and no speculation.
For other models and speculative decoding, see [layout examples](kv_layout_examples.md).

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

- For a single full-attention group, add `"declared_groups": 1` to the rank.
- Set `hash_block_size` in tokens on each rank. For example, use `"hash_block_size": 16` for `--prefix-match-unit 16`. You can omit it on HTTP only if automatic discovery reads a numeric `hash_block_size` from worker metrics. For gRPC, use a `grpc://` URL.
- Set `partial_hash_hits: true` when the worker can reuse prefixes at boundaries inside a cache block.
- If the worker sets `PYTHONHASHSEED`, copy its value into `hash_seed` as a string.
- For NIXL or Mooncake P/D, set `prefill_backoff` on each Prefill rank to match the worker. Use `{"min_tokens": 1, "checkpoint_alignment_tokens": 576}` only for a one-token backoff aligned to 576-token checkpoints. Omit the alignment when disabled.

## Static event endpoints

Use static event options when a worker cannot report its event sources, such as stock HTTP vLLM 0.30.0. This single-group example uses the default hash seed. Set `KV_TOPIC` to the current worker topic, `SERVED_MODEL` to its served model ID and the block size to its actual value.

```bash
vllm-router --policy kv_aware --worker-urls http://127.0.0.1:8000 \
  --kv-event-source 'http://127.0.0.1:8000=tcp://127.0.0.1:5557' \
  --kv-event-replay-source 'http://127.0.0.1:8000=tcp://127.0.0.1:5567' \
  --kv-event-topic "http://127.0.0.1:8000=$KV_TOPIC" \
  --kv-event-model "$SERVED_MODEL" --kv-event-block-size 16
```

In P/D, use `--pd-kv-events` for the live address. List publishers, replay addresses and topics in DP-rank order. Add a [layout file](#layout-template) only for group or hash rules the Router cannot derive.

## HTTP external DP

Use plain HTTP URLs at the default DP size. With
`--intra-node-data-parallel-size 2`, pin an endpoint serving only local
rank 0 to `@0` so the router does not also route requests to rank 1.
The IGW management API adds basic workers without rank expansion. Use a
plain HTTP URL there.

For regular (non-P/D) HTTP workers with automatic discovery, a transient
failure of the initial event-source probe leaves the worker on load-only
scoring. The router retries on the next refresh, then at intervals of at
least 30 seconds. HTTP 404 and 405 stop this initial discovery retry.

When a worker reports one nonzero publisher rank and `/metrics` confirms
the same single engine, Router credits its KV hits to local slot 0.
For example, if the publisher is rank 3, use the base URL as the key in
[`layout.json`](#layout-template) and set `"rank": 3`. Leave event endpoints
unset so Router discovers them. Forwarding, load and session affinity use
local ranks. Static event endpoints and multiple publishers disable remapping.

External rank and hash checks use `/metrics`. A hash change reported only
by `/server_info` does not revoke the mapping. A missing scrape preserves
an otherwise valid descriptor. If metrics are the only metadata source,
three consecutive failed probes retire the registration. Rebuilding it
requires fresh evidence. Unverified publishers get one early retry before
regular refresh resumes while the descriptor remains available.

## Versions

| vLLM | KV event discovery | Speculation support | vLLM-Ascend |
| --- | --- | --- | --- |
| 0.30.0 | gRPC. Stock HTTP uses [static event endpoints](#static-event-endpoints). | Zero hash lookahead. | [0.30.0](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.30.0) |
| 0.31.0–0.32.0 | HTTP and gRPC. | Zero hash lookahead. | [0.31.0rc1](https://pypi.org/project/vllm-ascend/0.31.0rc1/) and [0.32.0rc1](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.32.0rc1) |
| 0.33.0–0.34.0 | HTTP and gRPC. | Zero or nonzero hash lookahead. | Build against the matching vLLM version. |

## Check cache reuse

Router placement metrics estimate reuse from KV events. Worker metrics report actual cache hits.

The Router serves Prometheus metrics on a dedicated listener at `http://127.0.0.1:29000/metrics` by default. Configure its address with `--prometheus-host` and `--prometheus-port`. The following metrics help diagnose a publisher whose cache view stops advancing.

| Metric | What it tells you |
| --- | --- |
| `vllm_router_kv_source_last_event_age_seconds{source}` | Time since Router last read a matching live frame from the socket, or since the subscriber started. A rejected live frame still refreshes it. |
| `vllm_router_kv_source_state{source,state}` | Sampled every second for indexed subscriptions. The current state is 1 and the other three are 0. |
| `vllm_router_kv_batch_rejections_total{reason}` | `invalid_envelope` counts matching live messages with the wrong frame count or an invalid sequence once per receipt. `decode_failed` and `rank_mismatch` track payload decoding errors and wrong ranks. |
| `vllm_router_kv_events_total{event_type,status}` | Admitted store, remove, and clear events, including replay. An event that rejects a batch is counted once per attempt. For a rejected store, `root_hash_mismatch` means the first block failed the inferred root check. Check the publisher and Router hash settings. Malformed blocks still report `invalid_block`. |
| `vllm_router_kv_event_warnings_total{kind}` | Alert on duplicate non-device stores, unknown removals, capacity rejections, or stale sequences. A capacity rejection also appears in `kv_events_total` by event type. Do not add the two counts. |
| `vllm_router_kv_placement_lookups_total{result}` | Inspect routing outcomes for candidate bindings, including skipped lookups. A shared miss can affect several candidates. |
| `vllm_router_kv_index_requests_total{result}` | Measure index work. A shared lookup that rules out all candidates counts as one miss. Reusing a memoized result adds no lookup. |
| `vllm_router_kv_index_request_duration_seconds{op}` | Duration of index lookups and shared prefix probes that fall back to per-rank lookups. |

The recovery gauge uses the same numeric source slot as the age gauge.
A quiet source can remain `exact`. A fresh frame can arrive during repair.

- `cold` - Initial history or required hash proof is pending.
- `exact` - The visible history is continuous from sequence zero or an accepted worker clear.
- `degraded` - Repair is in progress, or compatibility mode has only fresh observations.
- `fallback` - Replay retries ran out or incompatible hashes block placement credit.

Retiring a source clears all four values. Signal-only observers have no recovery state.

The event and batch counters are totals per Router instance. Mooncake Store events have their own counter, `vllm_router_mooncake_events_total{result}`. A lookup combining worker and Store hits counts once. For an age series such as `source="3"`, find the latest `assigned KV source age metric` message with `metric_slot=3` in that instance's info log. It contains the worker instance ID, DP rank, and publisher endpoint. Slots can be reused, and an inactive slot reports `NaN`.

Use an idle pool with one scored worker and a fresh token-ID prompt. Set `SERVED_MODEL` to the ID returned by `/v1/models`. Set `WORKER_HTTP_URL` to the worker's HTTP metrics address, using Prefill for P/D. The example uses a 129-token prompt for a full-attention worker with 16-token blocks. Choose `PROMPT_TOKENS` above the cache-hit alignment for your layout and leave room for one output token.

Start Router with `RUST_LOG=info,vllm_router_rs::kv_index=debug`. After the warm-up, wait for `kv_index live sequence advanced` or `kv_index replay sequence advanced` in the Router log before pressing Enter.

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

### Reading KV prediction metrics

The `vllm_router_kv_predicted_cached_tokens` and `vllm_router_kv_actual_cached_tokens` histograms count the same HTTP attempts.
The prediction estimates total local and external reuse from the device prefix plus its longest indexed continuation, counting overlap once.
Hybrid layouts use their restore rules. A prediction, including zero, requires valid placement evidence at admission. Transfer discounts affect only routing cost.

If a miss observed during lookup expires before admission, Router can still
use independently verified hits to price the request. It withholds the
prediction, even for a positive hit, because the total reuse may have changed.

Set `stream_options.include_usage=true` for streaming and use an engine that reports total cached tokens.
SSE samples count only after a clean EOF without an error or abort. Multi-prompt requests need aggregate usage, which the current contract does not provide.

For native HTTP P/D, the prediction and actual count belong to the selected Prefill worker and rank. Decode must complete with usable usage; the cached-token count comes from the selected Prefill response.
Multi-turn Responses use the first turn's cached-token count when the backend supplies it.
Regular HTTP Program requests need a prediction for the bound worker. Opaque responses, Program-bound P/D paths that bypass prediction, and gRPC produce no pairs.

Use `vllm_router_kv_route_outcomes_total` to see which attempts contributed to the histograms and why others did not.

| Outcome reason | Meaning |
| --- | --- |
| `none` | A prediction and a comparable cached-token count were recorded. |
| `missing_usage`, `multi_prompt_usage_not_aggregate` | Cached-token details or a comparable aggregate count were unavailable. |
| `pd_usage_not_comparable` | The response format or usage does not identify a comparable Prefill count. |
| `stream_error` | An SSE error or aborted choice, an upstream body failure, or a client cancellation before EOF. |
| `invalid_usage`, `malformed_usage`, `malformed_json` | Cached counts were invalid or conflicting, or the usage frame or JSON body could not be parsed. |
| `oversized_json`, `oversized_sse_frame`, `incomplete_sse_frame` | The response or frame exceeded the observation limit, or the stream ended mid-frame. |
| `request_error`, `response_error`, `attempt_cancelled` | Dispatch failed, handling the response failed, or the attempt was dropped before recording a result. |
| `request_rejected`, `backend_error` | The HTTP response reported a client error or another unsuccessful status. |

### Per-request decision receipts

With [OpenTelemetry enabled](../cli_reference.md), each supported inference
`kv_aware` selection emits a `kv_route` span with these nine application fields:

| Field | Meaning |
| --- | --- |
| `policy` | `kv_aware`. |
| `stage` | `regular`, `prefill`, or `decode`. |
| `outcome` | A bounded selection or fallback reason. |
| `credited_tokens` | Estimated Prefill work avoided, after commit validation; not worker-reported cache reuse. |
| `new_prefill_tokens` | Remaining Prefill work when known; unavailable for Decode. |
| `limiting_group` | Unavailable until the provider exposes the limiting cache group. |
| `target_index` | Zero-based index in the worker slice entering selection. Native P/D indexes that slice before projecting eligible workers. Deferred Decode can use a filtered slice, including a single worker for bypass. Program and regular routing index their candidate slices. |
| `source_state` | `unavailable` until the provider exposes authoritative recovery state. |
| `overhead_micros` | Local selection-call time; excludes earlier preparation and network rendering. |

A numeric field with insufficient evidence is JSON `null` in
`KvDecisionReceipt` and `unavailable` in the span. A verified miss has
numeric zero credit. A zero-weight tier can also yield zero credit for a
real hit. Only a verified prefix miss produces `no_reusable_prefix`, and
a session pin keeps its `sticky_hit` reason even at zero credit.
When Regular history breaks a tie, the receipt records `history_hint`.
The selected worker still incurs the full Prefill charge with zero credited tokens.
For a batch, every prompt must have usable evidence.
If Store access expires, a local hit for one prompt cannot establish credit
for the whole batch. Integers above `i64::MAX` appear as decimal strings in OTel.

In native P/D, a rejected pair emits no decision spans. Each admitted
KV-aware stage has its own `kv_route` span. Look for
`prefill_dispatch` under the Prefill decision and `decode_dispatch` under
the Decode decision. Both dispatch spans cover their HTTP sends, including
when the stages run concurrently. A failed Prefill can end the request before Decode.
An accepted Prefill bypass sends only a Decode request, so no
`prefill_dispatch` is expected for that attempt.
A transport span alone does not imply a routing decision. For example,
some health checks use the same HTTP client without selecting a KV target.

## Optional prefix history

**Experimental, off by default.** Try this for recurring prefixes such as shared system prompts. When workers tie and every eligible worker has verified zero KV credit, the router may prefer the worker with the longest matching prefix seen in the last 60 seconds. History never discounts the input cost.

**Before you start**

- Use [Regular mode (colocated prefill and decode)](#colocated-prefill-and-decode) with at least two workers serving the same model. Enable [prefix caching and KV events](#worker-requirements) on each.
- Keep `--intra-node-data-parallel-size` at `1`. Leave Inference Gateway and Program scheduling off.
- Each worker URL must route to a single publisher rank. The router counts distinct ranks before filtering for subscribable endpoints. A gRPC live stream on a second rank disables history even if the static configuration subscribes only to rank 0. Two transports for the same rank count once. If the engine has no source discovery endpoint, verify the rank mapping before enabling history.

```bash
vllm-router --policy kv_aware --router-temperature 0 --kv-aware-completion-history \
  --worker-urls http://worker1:8000 http://worker2:8000
```

Omit `--kv-aware-completion-history` to disable both observation and tie-breaking. Worker discovery, recovery, KV credit and load accounting work independently of the option.

**Supported requests** use the base model without LoRA or `cache_salt`.

- **HTTP workers** — One prompt at `/v1/completions` or text chat at `/v1/chat/completions` with rendering enabled. With E+PD (`--epd-config`), all Chat requests, including text-only requests, use the transparent proxy and neither read nor record history. Eligible `/v1/completions` requests still use history.
- **gRPC workers** — One list of token IDs at `/v1/completions` only.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Worker reports reuse and Router stays at zero | Check that the worker publishes events and Router can reach both event ports. For a static source, confirm the model ID and publisher topic. |
| HTTP request routes without cache credit | Check the worker's render endpoint. For completions, you can send explicit prompt token IDs. If preparation fails, Router forwards the original request and scores that worker by load. Retries can reuse prepared inputs. |
| Alerts on `preparation_unavailable` miss slow workers | Slow or hung preparation is counted as `preparation_timeout` in `vllm_router_kv_routing_inputs_total`, including `transport="pd"` and `transport="pd_decode"`, and in the `fallback` label of `vllm_router_pd_prefill_decisions_total`. Match both values. |
| Requests with custom cache settings show no KV credit | Router falls back to load for unrecognized adapters, cache salts, or extensions. |
| Router rejects the layout | Use `--log-level debug` and inspect `worker-reported KV layout rejected`. Match the JSON to the actual model, rank, groups and speculation settings. |
| Worker reports `Address already in use` | Check HTTP, gRPC, event and connector ports. Reserve separate ranges for DP ranks. |
| Worker or Router restarted | If you set a worker topic manually, generate a fresh one on worker restart and update `--kv-event-topic` for static sources. Router uses the available replay history on restart. |
| Decode has no remote read | Check whether the prompt was already cached on Decode, the connector and role settings, and Decode's transfer log. |

For history, query `vllm_router_history_decisions_total{phase="regular_history"}` and inspect the `reason` label. It counts policy selection attempts, including retries. A history override does not imply a worker APC hit.

| History reason | What it means |
| --- | --- |
| `override` | History changed the worker choice. |
| `eligible_ordinary` | Normal routing already chose a worker with the best prefix match. |
| `no_overlap` | No tied worker recently handled a matching prefix. |
| `no_tie` | Normal routing found no tie to break. |
| `positive_credit` | At least one eligible worker had positive KV credit. |
| `missing_evidence` | Check the [request type](#optional-prefix-history) and [KV events on every worker](#worker-requirements). |
| `session_binding` | Session affinity took precedence. |

## Router options

See the [CLI reference](../cli_reference.md) for other Router flags and the [worker setup](#configure-the-workers) for vLLM flags.

### Routing and layout

| Option | Value | Default | Purpose |
| --- | --- | --- | --- |
| `--policy` | Policy name | `cache_aware` | Set `kv_aware` for colocated routing or as the default policy for both P/D stages. |
| `--worker-urls` | List of worker URLs | Empty list | Register a colocated pool of HTTP or gRPC workers. |
| `--intra-node-data-parallel-size` | Positive integer | `1` | Number of DP ranks per worker URL for DP-aware routing. |
| `--vllm-pd-disaggregation` | Flag | Off | Enable P/D routing. |
| `--prefill` | `URL [PORT or none]`, repeatable | No workers | Register a Prefill worker with an optional bootstrap port. |
| `--decode` | `URL`, repeatable | No workers | Register a Decode worker. |
| `--prefill-policy` | Policy name | Inherits `--policy` | Set `kv_aware` to score Prefill prefix reuse. |
| `--decode-policy` | Policy name | Inherits `--policy` | Set `kv_aware` to route Decode by context load. Enable Decode KV events to credit cache reuse. |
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
| `--kv-aware-completion-history` | Flag | Off | Use [recent prompt prefixes](#optional-prefix-history) to break ties between workers. |
| `--prefix-preparation-timeout-ms` | Integer from `1` to `60000` | `1000` | Deadline shared by the HTTP workers of one preparation fan-out to prepare token IDs through `/render` or `/tokenize`. Workers that miss it are skipped for scoring. |
| `--kv-event-strict-recovery` | Flag | Off | After loss of event history, require complete recovery or a worker KV cache clear before restoring cache credit. Requests continue routing by load during recovery. |

### Server, metrics, and logs

| Option | Value | Default | Purpose |
| --- | --- | --- | --- |
| `--port` | TCP port | `30000` | Set the Router's inference API port. |
| `--prometheus-host` | Bind address | `127.0.0.1` | Set the Router's metrics listening address. |
| `--prometheus-port` | TCP port | `29000` | Set the port for [Router cache metrics](#check-cache-reuse). |
| `--log-level` | Log level | `info` | Use `debug` to diagnose rejected layouts or event sources. |
