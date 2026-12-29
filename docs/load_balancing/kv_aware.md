# KV-aware routing

The `kv_aware` policy routes requests using estimated KV prefix reuse and worker load. It supports full and hybrid attention in colocated and prefill/decode disaggregated (P/D) deployments with HTTP or native gRPC vLLM workers.

## External placement index (`conductor`)

`kv_aware` can take its cache facts from a Mooncake Conductor instead of the
router's own event index. The backend and its settings live in **one JSON
document** rather than a set of flags, because they are one decision:

```json
{
  "backend": "conductor",
  "conductor": {
    "url": "http://conductor:13333",
    "tenant_id": "default",
    "heartbeat_secs": 10,
    "evidence_ttl_ms": 50,
    "hash": {
      "python_hash_seed": "0"
    }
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
vllm-router --policy kv_aware --kv-index-config kv-index.json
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

### Requirements

1. **`PYTHONHASHSEED` must be a decimal value or `"random"`.** Engines started
   without it resolve their hash root from `vllm-none-hash`, which Conductor's
   `ValidatePythonHashSeed` rejects. Set it on the engines and pin the same
   value in `hash.python_hash_seed` (required for `backend = "conductor"`).
2. **The hash algorithm is fixed to `sha256_cbor`.** The router's block chain
   is CBOR-only, so the document has no algorithm knob. The registered hash
   profile comes from the document's `hash` block; the cache identity (model,
   block size) still comes from the worker's verified layout, or in P/D with
   `--pd-kv-events` from that declaration's `model` / `block_size`.
3. **Requests need token ids.** Placement credit only applies to requests whose
   prompt the router can tokenize; a request without tokens reports
   `vllm_router_kv_placement_lookups_total{result="missing_tokens"}` and never reaches
   Conductor.
4. **A shared pool needs a source in the Conductor's own config.** Without one
   the `cpu_share` tier is structurally empty — not "no hits today" but "never
   reported at all". Declare the Store master under the Conductor's
   `kvevent_instance` with `"type": "Mooncake"`; the router is not involved.

`evidence_ttl_ms` is both the freshness window of one answer and the budget of
the query that produces it: a hit can never be credited after it expired.
`evidence_ttl_ms` must be between 1 and 60,000 ms. Control calls (`/register`,
`/unregister`, `/services`) use a fixed 1 s budget and a 100 ms connect budget.
The query circuit breaker always runs with fixed defaults (3 failures, 5 s
cooldown). `/services` entries without a matching `TenantID` are treated as not
live for this router and are re-registered on the next heartbeat. Under P/D, a
prefill price is prepared and validated at admission; waiting for the admission
lock longer than this window revokes the credit and prices the full prompt
instead, so a tight window can silently turn into "load only". A Conductor
restart forgets every dynamic registration; the router replays them on the
`heartbeat_secs` cadence (1–86400 seconds).

### Prefill/Decode disaggregation

The same document applies to P/D (`--prefill-policy kv_aware
--decode-policy kv_aware` works); both pools register their sources from
`--pd-kv-events` or discovery.

- **`--pd-kv-events` needs no replay endpoint for Conductor**; the router uses
  replay only in local subscription mode and sends it optionally on the wire.
- **`nixl_decode_credit` is not applied**: Conductor reports what an instance
  holds without separating blocks received from prefill from blocks already
  resident.
- **A removal unregisters the instance** once its last rank is gone, and the
  refresh loop reconciles on the `heartbeat_secs` cadence.

### Metrics

| metric | meaning |
|---|---|
| `vllm_router_conductor_query_seconds` | one observed model-context `/query` attempt (a lookup with several contexts records one sample per context; an `invariant` reject adds an error sample before the final `ok`) |
| `vllm_router_conductor_query_errors_total{reason}` | `timeout`, `unavailable`, `overloaded`, `rejected`, `decode`, `invariant` |
| `vllm_router_conductor_query_skipped_total{reason}` | `no_context`, `no_tokens`, `unencodable` — nothing was attempted |
| `vllm_router_conductor_registrations_total{outcome}` | `registered`, `unregistered`, `failed`, `unregister_failed`, `reconciled` |
| `vllm_router_conductor_registered_sources` | sources this router currently holds registered |
| `vllm_router_conductor_breaker_open` | 1 while the index is short-circuited |

A dead or unreachable Conductor never fails a request: its hits become misses
and the router scores on load alone. A document that selects `conductor` but
cannot be used is a startup error rather than a silent fallback to the local
index.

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

With automatic layout and publisher discovery, a single nonzero publisher
can supply KV credit to local slot 0 when the sole engine in `/metrics`
agrees. Other slots then receive no KV credit. Forwarding, load and session
affinity use local ranks. Multiple publishers, manual layouts
(`--kv-hybrid-layout`) and static event sources are excluded from remapping.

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

## Configure the workers

### Worker requirements

| Setting | What to configure |
| --- | --- |
| Prefix caching | Enable prefix caching with `--enable-prefix-caching`. |
| Hash algorithm | Use `--prefix-caching-hash-algo sha256_cbor` so Router and vLLM compute the same block keys. |
| Event hashes | Set `VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=0` to publish the full 32-byte hashes. |
| KV events | Enable events with `--kv-events-config`. Keep incremental reporting and replay enabled so Router can track cache changes and recover missed events. |
| HTTP text and chat | KV scoring uses the worker's render endpoint. Add `--enable-scale-out` if required. Simple text completions can use `/tokenize`. Router can score explicit prompt token IDs directly. |
| Colocated gRPC (optional) | Prefill progress requires the Rust frontend. Expected minimum versions are vLLM Router 0.2.0 and vLLM 0.37.0. Add `--enable-prefill-progress` to `vllm serve` or after `--` in `vllm-rs serve`. Without reports, Router keeps its initial estimate. |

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

Set each stage's ports, then run the [KV event setup](#set-the-event-ports) on Prefill. For HTTP hybrid attention, keep Program scheduling disabled and apply the [plugin setup](#automatic-layout-discovery-for-hybrid-attention) on HTTP Prefill. For [static gRPC Program routing](../program_scheduling/pd-program-scheduling.md#static-grpc-pd), hybrid attention requires NIXL, an explicit `--pd-pair` allowlist and a KV-aware Prefill policy.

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
- Bypass evaluates the Decode worker already selected for the request. `--session-affinity hard` or `soft` does not apply to `kv_aware` decode; that stage keeps `--kv-aware-session-affinity-ttl-secs`.

For stock vLLM with single-group full attention, enable [KV events](#set-the-event-ports)
on D with its own ports and topic. No worker patch or middleware is required.
Router sends the full request directly to D without `kv_transfer_params`.
The thresholds apply to Router's estimate. If cached blocks are evicted before
execution, D may recompute the entire prompt. Once Router dispatches to D,
it returns D's result without retrying through P.

Use automatic D event discovery on gRPC from vLLM 0.30.0 and HTTP from 0.31.0.
On **HTTP vLLM 0.30.0**, D has no `/kv_event_sources` endpoint. For single-group
full attention, add these Router flags using D's URL, reachable event ports,
current topic, served model ID and block size.

```bash
--pd-kv-events "$D_URL=tcp://127.0.0.1:5557" \
--kv-event-replay-source "$D_URL=tcp://127.0.0.1:5558" \
--kv-event-topic "$D_URL=$KV_TOPIC" \
--kv-event-model "$SERVED_MODEL" --kv-event-block-size 16
```

Use a fresh topic for each D start and restart Router with the updated topic.
HTTP 0.30.0 cannot report a change of publisher. A live address alone does
not enable bypass. Static gRPC sources, static hybrid layouts, EPD and IGW
are unsupported for bypass.

Bypass probes send `--api-key` only to configured worker URLs. For `grpc://`
workers, also set [`--allow-plaintext-grpc-worker-auth`](../backend/grpc.md#worker-authentication).
Use static URLs if probes require authentication.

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
| `--kv-aware-session-affinity-ttl-secs` | Integer from `1` to `31536000` seconds | Off | Enable session affinity with an idle expiration. In P/D, apply a soft preference to the session's Decode worker. `--session-affinity hard` or `soft` does not apply to `kv_aware`. |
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
