# KV-aware routing

The `kv_aware` policy routes requests using estimated KV prefix reuse and worker load. It supports full and hybrid attention in colocated and prefill/decode disaggregated (P/D) deployments with HTTP or native gRPC vLLM workers.

## External placement index (`conductor`)

`kv_aware` can take its cache facts from a Mooncake Conductor instead of the
router's own event index. The backend and its settings live in **one JSON
document** rather than a set of flags, because they are one decision:

```json
{
  "schema_version": 1,
  "backend": "conductor",
  "conductor": {
    "url": "http://conductor:13333",
    "tenant_id": "default",
    "heartbeat_secs": 10,
    "evidence_ttl_ms": 50,
    "hash": {
      "algorithm": "sha256_cbor",
      "python_hash_seed": "0"
    },
    "circuit_breaker": { "max_failures": 3, "cooldown_ms": 5000, "half_open_max": 1 }
  }
}
```

`backend` defaults to `local`, which keeps the in-process index. The document
describes **how the router talks to the Conductor**, not what the Conductor
indexes. Which sources exist — engines and shared-pool masters alike — is the
Conductor's own configuration (`kvevent_instance`), because the Conductor owns
those subscriptions. A Mooncake Store master is declared there with
`"type": "Mooncake"`; the router is not involved.

```bash
# Switch the document and, optionally, override its backend for an A/B run.
vllm-router --policy kv_aware --kv-index-config kv-index.json
vllm-router --policy kv_aware --kv-index-config kv-index.json --kv-index-backend conductor
```

### Registration

The router registers a worker once it can verify the worker's cache identity
(model and block size) and resolve its event endpoints. Each registration is one
`POST /register` per `(instance, dp_rank)`. Event endpoints come from the
worker's discovery report when it has one, otherwise from `--kv-event-source`
(colocated) or `--pd-kv-events` (P/D). A worker without a verified identity or
without endpoints is not registered and cannot earn placement credit; the
router logs why on the registration path.

Workers added after startup (`/add_worker`, service discovery) follow the same
path as startup workers. A removal unregisters every rank of the instance once
its last target is gone. Conductor has no lease, so `heartbeat_secs` re-registers
anything a Conductor restart forgot, including sources whose first registration
failed.

### What changes

- Conductor answers "which instance holds a prefix of this request, at which
  tier". The router still owns load, health, affinity and the final pick.
- Conductor's per-rank ceilings become `device → host → shared pool → disk`
  segments. The router's cost model credits the device prefix and the best
  continuation tier that covers its boundary, matching vLLM's two-segment reuse
  rule; `--kv-penalty-host` / `--kv-penalty-external` / `--kv-penalty-disk`
  price those tiers (`--kv-penalty-external` is what makes `cpu_share` hits
  worth anything).
- A response is credited only for ranks this router registered. Instances it did
  not register, and per-rank detail it cannot trust, are dropped.

### Requirements

1. **`PYTHONHASHSEED` must be a decimal value or `"random"`.** Engines started
   without it resolve their hash root from `vllm-none-hash`, which Conductor's
   `ValidatePythonHashSeed` rejects. Set it on the engines and pin the same
   value in `hash.python_hash_seed` (required for `backend = "conductor"`).
2. **The hash algorithm is `sha256_cbor`.** The router's block chain is
   CBOR-only; a different engine algorithm cannot be reproduced, so any other
   document value is rejected at startup. The registered hash profile comes
   from the document's `hash` block; the worker's layout declaration still
   supplies the cache identity (model, block size) and is required as usual.
3. **Requests need token ids.** Placement credit only applies to requests whose
   prompt the router can tokenize; a request without tokens reports
   `kv_placement_lookups_total{result="missing_tokens"}` and never reaches
   Conductor.
4. **A shared pool needs a source in the Conductor's own config.** Without one
   the `cpu_share` tier is structurally empty — not "no hits today" but "never
   reported at all". Declare the Store master under the Conductor's
   `kvevent_instance` with `"type": "Mooncake"`; the router is not involved.

`evidence_ttl_ms` is both the freshness window of one answer and the budget of
the query that produces it: a hit can never be credited after it expired.
Control calls (`/register`, `/unregister`, `/services`) use a fixed 1 s budget
and a 100 ms connect budget. Under
P/D, a prefill price is prepared at admission and validated at dispatch; a gap
longer than this window revokes the credit and prices the full prompt instead,
so a tight window can silently turn into "load only" under slow rendering. A
Conductor restart forgets every dynamic registration; the router replays them
on the `heartbeat_secs` cadence.

### Prefill/Decode disaggregation

The same document applies to P/D: with `--vllm-pd-disaggregation`, it reaches
the top-level policy and every stage policy that is itself `kv_aware`
(`--prefill-policy kv_aware --decode-policy kv_aware` works), and both pools
register their sources with the Conductor from `--pd-kv-events` declarations or
discovery. Differences from regular mode:

- **Two pools, two price tables.** Prefill is priced on the un-cached prompt;
  Decode is priced on live occupancy plus the context it must newly allocate.
  Both come from the same external index.
- **`--pd-kv-events` needs no replay endpoint for Conductor.** The router only
  uses replay in local subscription mode; the Conductor receives it as an
  optional field on the wire when the declaration provides one.
- **`nixl_decode_credit` is not applied.** The local index discounts a Decode
  hit when a remote prefill pull is longer than what the instance holds, because
  vLLM replaces the partially filled checkpoint page. The Conductor reports what
  an instance holds, aggregate over its own tiers, and does not separate
  "received from prefill" from "already resident" — applying the local rule to
  it would discount a number the rule was never defined for.
- **A removal unregisters the instance** once its last rank is gone, and the
  refresh loop reconciles the index on the `heartbeat_secs` cadence.

### Metrics

| metric | meaning |
|---|---|
| `vllm_router_conductor_query_seconds` | one `/query` round trip |
| `vllm_router_conductor_query_errors_total{reason}` | `timeout`, `unavailable`, `overloaded`, `rejected`, `decode`, `invariant` |
| `vllm_router_conductor_query_skipped_total{reason}` | `no_context`, `no_tokens`, `unencodable` — nothing was attempted |
| `vllm_router_conductor_registrations_total{outcome}` | `registered`, `unregistered`, `failed`, `unregister_failed`, `reconciled` |
| `vllm_router_conductor_registered_sources` | sources this router currently holds registered |
| `vllm_router_conductor_breaker_open` | 1 while the index is short-circuited |

A dead or unreachable Conductor never fails a request: its hits become misses
and the router scores on load alone. A document that selects `conductor` but
cannot be used is a startup error rather than a silent fallback to the local
index.

## Versions

| vLLM | KV event discovery | Speculation support | vLLM-Ascend |
| --- | --- | --- | --- |
| 0.30.0 | gRPC. Stock HTTP uses [static event endpoints](#static-event-endpoints). | Zero hash lookahead. | [0.30.0](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.30.0) |
| 0.31.0–0.32.0 | HTTP and gRPC. | Zero hash lookahead. | [0.31.0rc1](https://pypi.org/project/vllm-ascend/0.31.0rc1/) and [0.32.0rc1](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.32.0rc1) |
| 0.33.0–0.34.0 | HTTP and gRPC. | Zero or nonzero hash lookahead. | Build against the matching vLLM version. |

## Configure the workers

### Worker requirements

| Setting | What to configure |
| --- | --- |
| Prefix caching | Enable prefix caching with `--enable-prefix-caching`. |
| Hash algorithm | Use `--prefix-caching-hash-algo sha256_cbor` so Router and vLLM compute the same block keys. |
| Event hashes | Set `VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=0` to publish the full 32-byte hashes. |
| KV events | Enable events with `--kv-events-config`. Keep incremental reporting and replay enabled so Router can track cache changes and recover missed events. |
| HTTP text and chat | KV scoring uses the worker's render endpoint. Add `--enable-scale-out` if required. Simple text completions can use `/tokenize`. Router can score explicit prompt token IDs directly. |

Router can derive the layout for single-group full attention with discoverable KV events, the default hash seed, and no sliding window or speculation. For hybrid attention, use [automatic layout discovery with HTTP workers](#automatic-layout-discovery-for-hybrid-attention) or [a layout file with native gRPC workers](#manual-configuration).

HTTP workers prepare token IDs under one shared `--prefix-preparation-timeout-ms` deadline per request (default 1000). A worker that has not answered by then is counted as `preparation_timeout` and skipped for cache scoring; if busy workers prepare slowly, raise the deadline, for example to `2000`.

### Set the event ports

Before each start, run this in the terminal of each worker that Router scores with `kv_aware`. The JSON sets live port `5557` and replay port `5558`. Reserve separate port ranges for workers on the same host, allowing for vLLM's DP-rank offsets.

```bash
export VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=0
read -r KV_TOPIC < /proc/sys/kernel/random/uuid
KV_EVENTS='{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:5557","replay_endpoint":"tcp://*:5558","topic":"'"$KV_TOPIC"'"}'
```

### Automatic layout discovery for hybrid attention

Validated on NVIDIA with vLLM 0.34 and on Ascend A5 with the vLLM-Ascend `v0.32.0rc1-a5` image. Use [manual configuration](#manual-configuration) on builds without a compatible layout report.

Restrict worker HTTP ports to Router's private network. The discovery endpoints are unauthenticated and outside the paths protected by vLLM's `--api-key`.

Install `vllm-router` in the vLLM environment of each HTTP worker that Router scores with `kv_aware`. Run the command below before starting the worker.

```bash
export VLLM_PLUGINS="${VLLM_PLUGINS:+$VLLM_PLUGINS,}vllm-router-kv-aware"
```

When creating the list, include any other plugins your worker needs. With the vLLM-Ascend platform and KV connector plugins, use `export VLLM_PLUGINS=ascend,ascend_kv_connector,vllm-router-kv-aware`.

## Deploy

Set `MODEL` to the checkpoint in each worker terminal. Run worker and Router commands in separate terminals. The examples use loopback addresses. For separate hosts, bind workers to addresses reachable from Router and use those addresses in the worker URLs. Use one worker protocol per pool.

### Colocated prefill and decode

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

#### gRPC workers

Use either native launcher. `vllm-rs serve` works from vLLM 0.30.0. Match its release to the Python engine. `vllm serve --grpc-port` is available from vLLM 0.32.0.

```bash
vllm-rs serve "$MODEL" --host 127.0.0.1 --grpc-port 50051 -- \
  --enable-prefix-caching --prefix-caching-hash-algo sha256_cbor --kv-events-config "$KV_EVENTS"
```

```bash
VLLM_USE_RUST_FRONTEND=1 vllm serve "$MODEL" --host 127.0.0.1 --grpc-port 50051 \
  --enable-prefix-caching --prefix-caching-hash-algo sha256_cbor --kv-events-config "$KV_EVENTS"
```

```bash
# Router terminal, hybrid attention
vllm-router --policy kv_aware --worker-urls grpc://127.0.0.1:50051 \
  --kv-hybrid-layout layout.json
```

For gRPC text and chat, Router loads the tokenizer from the model path in the request. Set `VLLM_ROUTER_TOKENIZER` in the Router terminal if that path is unavailable there or the request uses a served alias. See [gRPC API compatibility](../backend/grpc.md#api-compatibility).

### P/D routing

These examples use GPU workers with `NixlConnector`. Use the same checkpoint and engine version on both stages. For separate hosts, set `VLLM_NIXL_SIDE_CHANNEL_HOST` to a reachable address on each worker. For NIXL Mamba transfers, set `VLLM_SSM_CONV_STATE_LAYOUT=DS` on both workers. For other connectors, see [Router options](#routing-and-layout).

#### Set worker ports and transfer parameters

Set each stage's ports, then run the [KV event setup](#set-the-event-ports) on Prefill. For hybrid attention, keep Program scheduling disabled. Apply the [plugin setup](#automatic-layout-discovery-for-hybrid-attention) on HTTP Prefill.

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

Run either worker command on each stage with its ports and transfer configuration. Supply the worker URLs directly and use the [tokenizer setup for colocated gRPC](#grpc-workers).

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
# Router terminal, hybrid attention
vllm-router --vllm-pd-disaggregation \
  --prefill grpc://127.0.0.1:50051 --decode grpc://127.0.0.1:50052 \
  --prefill-policy kv_aware --decode-policy round_robin \
  --kv-hybrid-layout layout.json
```

To use `--decode-policy kv_aware`, run the [event setup](#set-the-event-ports) on Decode with separate event ports. For hybrid attention, enable the plugin on HTTP Decode or include gRPC Decode in `layout.json`. HTTP Decode scoring requires explicit prompt token IDs.

#### P/D worker pairs

When one Router serves multiple transfer-compatible groups, add one `--pd-pair PREFILL=DECODE[,DECODE...]` per Prefill worker. Use base URLs without DP-rank suffixes.

```bash
--pd-pair 'http://p1:8000=http://d1:8000,http://d2:8000' \
--pd-pair 'http://p2:8000=http://d3:8000'
```

## Mooncake Store events

Add `--mooncake-store-events tcp://mooncake-master:5557` to your `kv_aware`
Router command.

- On Mooncake Master v0.3.14, [enable KV events with raw keys](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/deployment/mooncake-store-deployment-guide.md#kv-cache-event-publisher) on port `5557`. Set `--kv_events_backend_id` to the connector's `master_server_address`, such as `mooncake-master:50051`.
- On workers using `MooncakeStoreConnector`, set `MOONCAKE_CONFIG_PATH`, leave `MC_MS_AUTO_DISC=0`, and enable the [KV layout plugin](#automatic-layout-discovery-for-hybrid-attention). Automatic setup covers base-model requests on vLLM 0.34 HTTP and native gRPC builds that report the Store layout.
- For automatic discovery with `MultiConnector`, configure a single `MooncakeStoreConnector` as the first child.

Workers without a Store layout report use `--kv-hybrid-layout layout.json` with
`mooncake_pools`. Add this field alongside `ranks` in the worker's layout. This
single-group example uses a 16-token chunk and one Store object per chunk.

```json
{
  "mooncake_pools": [{
    "namespace": null,
    "access": {
      "data_master": "mooncake-master:50051",
      "backend_id": "mooncake-master:50051",
      "tenant_id": "default",
      "groups": [{
        "group_idx": 0,
        "chunk_tokens": 16,
        "object_prefixes": ["model@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0@"]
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

Native gRPC workers with hybrid attention require a layout file. HTTP workers can also use an explicit layout. Create `layout.json` using the [layout template](#layout-template) and pass `--kv-hybrid-layout layout.json` to Router. For P/D, include each worker using `kv_aware`.
If Router cannot discover the KV event addresses, use the
[static event options](#static-event-endpoints).

### Layout template

Use the worker URL as the key in `layout.json`. For the gRPC examples above, use `grpc://127.0.0.1:50051`.

Add one `ranks` entry per DP rank to score. Use `rank: 0` for one rank. Put the cache groups in `groups` and set `speculative_tokens: 0` when speculation is off. For a manual layout with a single full-attention group, add `"declared_groups": 1` to that rank.

Read `kv cache group sizes` in each worker's startup log. Copy each value to `groups[].block_size` in the printed order. For example, `kv cache group sizes (576, 576, 576, 576)` means groups 0 through 3 each use 576-token blocks.

This Qwen3.5-4B HTTP example uses those four groups and one DP rank. Router discovers the hash block size separately. See [model-specific layout examples](kv_layout_examples.md) for additional profiles.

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

Router placement metrics estimate reuse from KV events. Worker metrics report actual cache hits.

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
| `--prefix-preparation-timeout-ms` | Integer from `1` to `60000` | `1000` | Deadline shared by the HTTP workers of one preparation fan-out to prepare token IDs through `/render` or `/tokenize`. Workers that miss it are skipped for scoring. |
| `--kv-event-strict-recovery` | Flag | Off | After loss of event history, require complete recovery or a worker KV cache clear before restoring cache credit. Requests continue routing by load during recovery. |

### Server, metrics, and logs

| Option | Value | Default | Purpose |
| --- | --- | --- | --- |
| `--port` | TCP port | `30000` | Set the Router's inference API port. |
| `--prometheus-host` | Bind address | `127.0.0.1` | Set the Router's metrics listening address. |
| `--prometheus-port` | TCP port | `29000` | Set the port for [Router cache metrics](#check-cache-reuse). |
| `--log-level` | Log level | `info` | Use `debug` to diagnose rejected layouts or event sources. |
