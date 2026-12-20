# Peer fetch for kv_aware

**Terms.** *Peer fetch* is this feature: the router plans whether a picked worker should fetch a prefix from a peer (`--peer-fetch-*`, `peer_fetch:`, `vllm_router_peer_fetch_*`) and, in active mode, tells the engine to do it through `kv_transfer_params`. *KV transfer* elsewhere in the router means the PD connector and the tier credits (`--kv-penalty-*`). In the code, the *transfer planner* (`transfer_planner`, `plan_transfer`) is the peer fetch planner, and a *transfer plan* (`PeerFetchPlan`, `last_transfer_plan`) is one planned peer fetch: source, destination and the block range to fetch.

## What it does

`kv_aware` picks a worker for each request. Sometimes the worker it picks is idle but has no cache, while a busy peer holds the request's prefix. The transfer planner asks one question after the pick: would it be cheaper for the picked worker to fetch the prefix from that peer than to recompute it, or than to wait on the busy peer?

- **`off`** (default): no planner, no extra work.
- **`shadow`**: the planner runs and its answer is counted. Routing and the request are unchanged.
- **`active`**: as shadow, and a planned request also carries `kv_transfer_params` so the destination engine fetches the prefix from the source.

The planner never changes which worker is picked, in any mode.

## One planning attempt

```mermaid
sequenceDiagram
    participant C as Client
    participant R as Router (kv_aware)
    participant P as Planner (plan_transfer)
    participant D as Destination worker
    participant S as Source worker

    C->>R: request
    R->>R: 1. look up the prompt's blocks in the KV index
    R->>R: 2. score workers and pick the destination
    R->>P: 3. picked worker, peers, loads, destination's index hits
    P->>P: 4. rank peers that share the destination's cache identity
    P->>P: 5. run the gates on each peer in rank order
    P-->>R: 6. a plan for every peer that passes (best first), or the skip reason
    R->>R: 7. count vllm_router_peer_fetch_plans_total{outcome} (once, for the best plan)
    alt shadow mode, or no plan
        R->>D: 8a. request, unchanged
    else active mode and a plan
        R->>R: 8b. check the destination, then try the planned sources in rank order: look up the first source's peer address and take an in-flight slot, falling back to the next source if a check fails
        R->>D: 9. request + kv_transfer_params (granted source's address)
        D->>S: 10. peer lookup and KV read (engine to engine)
        R->>R: 11. count vllm_router_peer_fetch_requests_total{outcome}
    end
    D-->>C: response
    R->>R: 12. free the in-flight slot at the route's first streamed output event, or when the response ends
```

Steps 1 to 7 are the same in shadow and active mode, except that a shadow run with `ignore_capability` skips the capability check in step 5. Steps 8b to 12 exist only in active mode.

## Decision flow

Checks run in this order. The first one that fails gives the outcome label.

**Before the planner (call site, `kv_aware.rs`):**

| Check | Outcome label |
|---|---|
| The client set `prompt_logprobs` or `prompt_logprob_token_ids` (the engine computes every prompt token for these, so it reads no external KV; the request still gets its KV-aware worker but takes no source permit). Typed path (`route_typed_request`) only, see below | `prompt_logprobs` |
| The pick came from a session binding | `session_binding` |
| The request has no token ids to match | `missing_tokens` |

The transparent proxy path (`route_transparent`) does not run the `prompt_logprobs` check: there such a request is planned like any other, so shadow mode counts it under its planner outcome (`planned` included), and active mode catches it later as `vllm_router_peer_fetch_requests_total{outcome="prompt_logprobs"}`.

**Planner, request level (`plan_transfer`, `peer_fetch.rs`):**

| Check | Outcome label |
|---|---|
| Planner disabled or its constants invalid | `disabled` |
| Picked position is outside the peer list (a router bug) | `misaligned_input` |
| Destination's cache key unknown | `unverified_identity` |
| No lookup of the destination's own prompt (no tokens, several prompts, no credit) | `unknown_destination_input` |
| No other worker shares the destination's cache identity | `no_peer` |

**Peer ranking.** Peers that share the destination's cache identity are ranked by: longest prefix of the destination's prompt first, then fewer active requests, then position. A peer's prefix is measured from the destination's own prompt lookup, so it always describes tokens the destination's prompt contains. Only `Device` blocks from block 0 count, continued by `HostPinned` segments; `Disk` and `External` are ignored.

**Planner, per peer, in rank order (`plan_from_source`):**

| # | Check | Outcome label |
|---|---|---|
| 1 | Peer was excluded for this request (retry) | `source_excluded` |
| 2 | Source cannot send to destination (skipped in shadow with `ignore_capability`) | `incompatible` |
| 3 | Peer's prefix is not longer than the destination's | `picked_holds_longest_prefix` |
| 4 | Peer holds fewer than `min_prefix_blocks` extra blocks | `prefix_too_short` |
| 5 | Peer has fewer than `source_load_threshold` active requests | `source_not_busy` |
| 6 | Nothing left to credit (the last prompt token is never credited) | `prefix_too_short` |
| 7 | Cost rule fails (below) | `cost_rule` |

Every peer that passes all seven is planned, in rank order, and the request is counted once as `planned`. The best-ranked plan is the one that is counted, estimated and reported (the saved-time and cost metrics, and the `KV transfer plan` DEBUG log, which also carries `candidate_sources`, the number of plans); the others are fallbacks for active mode, all sharing the request's plan id.

**Which reason is reported when no peer passes.** One request produces one outcome. The planner reports the reason of the highest-ranked peer, but prefers a peer that failed an ordinary check (3 to 7) over one that failed 1 or 2. A retry exclusion or a layout mismatch on the longest holder says less about lost transfers than why the next usable holder was rejected. So the counter answers "why did the best *usable* peer not qualify", not "why did the longest holder not qualify".

## Cost rule

A plan is made only if both hold:

```
fetch_ms    < wait_ms
transfer_ms < saved_ms * margin
```

| Term | Formula | Inputs come from |
|---|---|---|
| `credited` | `min(missing_blocks * block_size, input_tokens - 1 - dest_prefix_blocks * block_size)` | KV index hits for the destination's prompt |
| `transfer_ms` | `transfer_fixed_ms + credited * transfer_us_per_token / 1000` | `--peer-fetch-fixed-ms`, `--peer-fetch-us-per-token` |
| `dest_queue_ms` | `dest.active_prefill_tokens * prefill_us_per_token / 1000` | router's in-flight accounting, `--peer-fetch-prefill-us-per-token` |
| `source_wait_ms` | `source.active_prefill_tokens * prefill_us_per_token / 1000` | same |
| `fetch_ms` | `dest_queue_ms + transfer_ms + prefill(remaining on destination after the fetch)` | remaining tokens use the routing estimate (tier credits `--kv-penalty-*`) |
| `wait_ms` | `source_wait_ms + prefill(remaining on source)` | same routing estimate |
| `saved_ms` | `prefill(destination remaining before - after the fetch)` | same |

`prefill(n) = n * prefill_us_per_token / 1000`.

**Worked example** (defaults: block size 16, 50 us/token prefill, 5 ms + 5 us/token transfer, margin 0.8). Prompt is 2,000 tokens. Destination is idle with no cache. Source holds 100 device blocks, has 4 active requests and 10,000 queued prefill tokens.

- `credited = min(100 * 16, 1999 - 0) = 1600` tokens
- `transfer_ms = 5 + 1600 * 0.005 = 13`
- `saved_ms = 1600 * 0.05 = 80`
- `dest_queue_ms = 0`, `source_wait_ms = 10000 * 0.05 = 500`
- `fetch_ms = 0 + 13 + prefill(400) = 33`
- `wait_ms = 500 + prefill(400) = 520`
- Rule: `33 < 520` and `13 < 80 * 0.8 = 64`. Planned.

## Known bias in the estimates

The planned rate from shadow mode is an upper estimate. Read it with these four facts in mind.

1. **The wait path is priced as serial time.** `source_wait_ms` treats the source's queued tokens as if they run one after another. Routing itself scores workers as `(new prefill + queued tokens) * (active requests + 1)`, so the two numbers are not on the same scale, and a batching engine drains its queue faster than the serial estimate. This overstates `wait_ms`.
2. **The source's export work is free.** `fetch_ms` has no term for the busy source serving the read. This understates `fetch_ms`.
3. **The counter counts selections, not requests.** `vllm_router_peer_fetch_plans_total` is incremented once per selection. A retried request is counted again, and there is no per-request total to divide by.
4. **Host-memory blocks are counted as sendable, but the engine serves GPU blocks only.** The planner treats a peer's `HostPinned` blocks as exportable. The vLLM NIXL peer lookup pins and serves GPU blocks only, so the destination fetches the GPU part and computes the rest. A fetch is never wrong, only slower than estimated. This overstates `saved_ms` for peers that hold much of the prefix in host memory. It goes away once the engine can pin and serve host blocks under the same lease as GPU blocks, which is the intended follow-up on the engine side.

Points 1, 2 and 4 all favour `planned`. Calibrate the constants against a measured baseline before acting on the rate.

## Modes and settings

| Mode | `ignore_capability` | What a plan needs | What happens to a planned request |
|---|---|---|---|
| `off` | any | (no planner) | nothing |
| `shadow` | `false` (default) | shared cache identity, plus: source can export, destination can import, same connector, version and layout fingerprint | counted, request unchanged |
| `shadow` | `true` | shared cache identity only | counted, request unchanged |
| `active` | `false` (`true` is rejected at startup) | same as default shadow | counted; then see below |

A default shadow run makes the plans active mode would make, so its rate predicts active mode. `--peer-fetch-ignore-capability` answers a different question: how much peer fetch would save once every worker declares a compatible capability. The router logs a warning at startup when it is set. Without it, `plans_total{outcome="incompatible"}` shows how often the capability check decided the outcome. It is counted once per selection, and only when no peer failed a later check (3 to 7, see "Which reason is reported"), so it undercounts the selections the check blocked.

In `active` mode a planned request goes through these checks, in order. Each failure that ends the attempt is counted on `vllm_router_peer_fetch_requests_total{outcome}` and the request is sent unchanged; a source-level failure ends it only when no other planned source can be granted (see **Source fallback**). The request-level checks (gRPC destination, destination registration) run once and run before any source is tried, so a failure there takes no slot on any source. The source-level checks (the source's registration, `no_peer_endpoint`, `untrusted_endpoint`, `inflight_cap`) run per planned source in rank order, and the first source that passes all four is granted. Only POST requests reach these checks: the router reads token ids only from POST bodies, so any other method ends at `session_binding` (when it already has a session binding) or `missing_tokens` in `plans_total`, and never takes a source slot.

| Check | Outcome |
|---|---|
| Destination is a gRPC worker | `grpc_destination` |
| Destination registration changed since planning (checked before the sources) | `registration_changed` |
| Source registration changed since planning | `registration_changed` |
| Source has no engine-reported peer address | `no_peer_endpoint` |
| Source's reported side-channel host is not trusted (see **Trust** below) | `untrusted_endpoint` |
| Source already has `max_inflight_per_source` fetches in flight | `inflight_cap` |
| Client sent its own `kv_transfer_params` | `client_params_present` |
| Client set `prompt_logprobs` or `prompt_logprob_token_ids` on a path that did not skip planning (the proxy path); the normal path skips earlier, see above | `prompt_logprobs` |
| Body is not a JSON object | `invalid_body` |
| Otherwise | `sent` |

**Source fallback.** If the best-ranked source fails a source-level check, the next planned source is tried, and so on down the ranking; the first that passes is granted and its address is sent. The source-level labels are recorded only when no planned source could be granted, and the one recorded is the best-ranked source's failure. A request that falls back to a lower-ranked source therefore records none of them, and a request with a single planned source reports exactly the failure of that source. Only a source that passed the planner is a candidate: a peer the planner rejected is never tried. A source passed over takes no slot. The lower-ranked sources are checked against the registrations the planner saw, like the best one; a source the router cannot match to a worker in the selection snapshot is left out, while a source that is matched but has no registration is kept and fails as `no_peer_endpoint`. Each grant that uses a source other than the best is logged at `DEBUG` with its rank and URL.

**Slot lifetime.** A granted source slot is held until prefill is over, since the fetch happens during prefill. On a successful SSE response the router watches for the first output event of the request's route:

| Route | Event that frees the slot | Events that do not |
|---|---|---|
| `/v1/completions`, `/v1/chat/completions` | the first event with a non-empty `choices` list (vLLM sends it only after the engine's first output: the first text for a completion, the role-only delta for chat) | SSE comments (heartbeats), events without `choices`, usage-only events (`choices: []`), error events |
| `/v1/responses` | the first event whose `type` ends in `.delta` (`response.output_text.delta`, `response.reasoning_text.delta`, `response.function_call_arguments.delta`, ...) | `response.created` and `response.in_progress` (sent before the engine runs), `response.output_item.added`, `response.content_part.added`, other non-delta events, SSE comments, error events |

Every other response keeps the slot until the body ends or the client disconnects: any other route (such as `/generate`), a non-streaming response, an error status, or a stream that never sends the route's output event. On `/v1/responses`, an output with no `.delta` event (a web search, for instance) frees the slot at the next delta or at the end of the response.

**Where capabilities come from.**
- *Engine-reported:* a worker's `peer_lookup` record on `/kv_event_sources` gives both a capability and a peer address (host, port, engine id, TP/DCP/PP sizes). The record is described below.
- *Static:* `--peer-fetch-capability WORKER_URL=JSON` (repeatable) gives a capability only. It is the only way to set `peer_fetch.capabilities`: the router reads no config file, and the Python launcher has no peer fetch options. A static entry wins over the engine's capability for the same worker, but the router still stores the address from the engine's `peer_lookup` record. In active mode a static source is fetchable when its engine reports that address and the address passes the trust check below, and ends as `no_peer_endpoint` when it reports none. Example:

  ```bash
  --peer-fetch-capability 'http://10.0.0.1:8000={"connector":"nixl","connector_version":"1","layout_fingerprint":"llama70b-fp8-tp8-b16","side_channel_host":"192.168.7.1"}'
  ```

  `can_export` and `can_import` default to `true`. `side_channel_host` is optional and only used by the trust check. The flag needs `--policy kv_aware` and `--peer-fetch-mode shadow` or `active`; an unknown key, an empty field or a repeated worker URL fails at startup.

**The `peer_lookup` record.** `/kv_event_sources` returns a JSON object keyed by DP rank as a string (`"0"`, `"1"`, ...). A key that is not a number is skipped without a warning. Each rank's entry may carry a `peer_lookup` object. The router attaches to a worker the record of the worker's own DP rank, or of rank `"0"` when the worker has no DP rank.

```json
{
  "0": {
    "endpoint": "tcp://*:5557",
    "topic": "",
    "peer_lookup": {
      "enabled": true,
      "engine_id": "engine-0",
      "side_channel_host": "10.0.0.5",
      "side_channel_port": 5600,
      "tp_size": 2,
      "dcp_size": 1,
      "pp_size": 1,
      "connector": "nixl",
      "connector_version": "1",
      "layout_fingerprint": "qwen3-8b-bf16-tp2"
    }
  }
}
```

| Field | Type | Valid value | What the router does with it |
|---|---|---|---|
| `enabled` | bool | `true` | A record with `false` is dropped |
| `engine_id` | string | not blank | Sent to the destination as `remote_engine_id` |
| `side_channel_host` | string | not blank | Sent as `remote_host` |
| `side_channel_port` | integer | 1 to 65535 | Sent as `remote_port` |
| `tp_size` | integer | 1 or more | Sent as `tp_size` |
| `dcp_size` | integer | 1 or more | Sent as `dcp_size` |
| `pp_size` | integer | 1 or more | Sent as `pp_size` |
| `connector` | string | not blank | Capability: must equal the other worker's, unless a shadow run sets `ignore_capability` |
| `connector_version` | string | not blank | Capability: must equal the other worker's, unless a shadow run sets `ignore_capability` |
| `layout_fingerprint` | string | not blank | Capability: must equal the other worker's, unless a shadow run sets `ignore_capability` |

- Every field is required. A missing field reads as `false`, `""` or `0` and fails validation.
- `connector`, `connector_version` and `layout_fingerprint` are trimmed before they are compared, the same as a static capability's, so `"nixl "` matches `"nixl"`. The address fields are sent exactly as reported.
- An engine record gives the worker a capability that can both export and import.
- The address fields are passed through to the destination's `kv_transfer_params`, together with `"do_remote_prefill": true` and `"peer_lookup": true`. The router does not interpret the sizes.
- Unknown keys are ignored. A `null` or absent `peer_lookup` means no record.
- A record that fails a check above is dropped with a warning naming the worker, the rank and the reason.
- A `peer_lookup` value that is not an object, or that has any field of the wrong type, is read as an empty record. It is dropped like any record that fails the checks, and the warning gives the reason `not enabled`, whichever field was wrong.
- A dropped record never fails discovery. The rest of the response, and the worker's other ranks, are still used.
- Discovery reads the record when a worker is added. When it finds no valid record, the worker gets no address and any engine-reported capability it had is removed. A static capability is kept.
- A changed record is picked up only when the worker is removed and added again.

**Registration binding.** The planner checks a source's layout against the record it read. Discovery can replace a worker's record (new engine id, port or layout) for the same URL after the planner read it. So the grant fetches only if the destination and the granted source still have the record and registration the planner saw, and it uses the address from that record. The destination is checked first; a source whose registration changed is passed over for the next source (see **Source fallback**). `registration_changed` is recorded when the destination changed, or when no source can be granted and the best-ranked source's failure is a changed registration. In either case the request is sent unchanged, never with the old cache credit. Re-polling an identical record does not count as a change.

**Trust.** The router does not verify the side-channel address an engine reports, and in active mode the destination engine connects to it. So a grant requires the reported `side_channel_host` to be one the operator vouches for:
- by default, the host of the source's registered worker URL (`http://10.0.0.1:8000@2` gives `10.0.0.1`);
- when the operator pinned one for that worker with `"side_channel_host"` in `--peer-fetch-capability`, that host instead. With a pin, the worker URL's host no longer qualifies.

Hosts are compared without case, IPv6 brackets, port or DP-rank suffix; DNS names are compared as written, not resolved. The port and `engine_id` are not checked. A failed check is logged at `WARN` for every source that is tried and fails it (sources after the granted one are never checked), takes no source slot, and falls back to the next planned source. When no source can be granted, the best-ranked source's failure is counted as `untrusted_endpoint` if it was the trust check, and the request is sent unchanged. Shadow mode never sends an address, so it is unaffected. Deployments whose side channel uses a different network interface than the worker URL must pin that host, or active mode sends no fetches.

**Kill switch.** `POST /peer_fetch` with `{"enabled": false}` stops peer fetches on every active-mode `kv_aware` policy of the router at once; `{"enabled": true}` resumes them.
- Routing, planning and the `planned` count on `vllm_router_peer_fetch_plans_total` continue as before. A planned request is sent without `kv_transfer_params` and is not counted on `vllm_router_peer_fetch_requests_total`, as in shadow mode.
- It takes effect for selections made after the call. Fetches already in flight finish normally.
- The state is held in memory only. A restart returns to the configured mode.
- It covers one router instance. With several router replicas, call each one.
- It is a manual switch, not a circuit breaker: the router never flips it by itself.
- It uses the same authorization as the other admin routes. Any key accepted by one of the `api_key_validation_urls` can flip it, and when none are configured the endpoint is open.

`GET /peer_fetch` returns the current state. `POST /peer_fetch` takes a JSON object with one boolean field:

```json
{"enabled": false}
```

Both return the state after the call:

```json
{
  "enabled": false,
  "policies": [
    {"models": ["my-model"], "default": true}
  ]
}
```

| Field | Meaning |
|---|---|
| `enabled` | The switch: `true` lets active-mode policies fetch, `false` stops them |
| `policies` | Each active-mode `kv_aware` policy instance the switch covers; empty when no policy is in active mode |
| `policies[].models` | Model ids routed by this instance, sorted. Empty until a worker registers |
| `policies[].default` | Whether this instance is the router's main policy |

| Status | When |
|---|---|
| 200 | `GET`, or a `POST` that set the state |
| 400 | The `POST` body is not a JSON object with a boolean `enabled`; the body is `{"error": "..."}` |
| 401 | API keys are configured and the request has no accepted key. Checked before the body is parsed, so a bad body is a 400 only after authorization |
| 409 | No policy is in active mode: `{"error": "no policy in active mode"}`. The state is not changed |

Each successful `POST` is logged at `WARN` with the new state and sets `vllm_router_peer_fetch_enabled`.

**Not supported.**
- Prefill/decode (PD) routing: any mode other than `off` is rejected at startup.
- gRPC workers with `active`: rejected at startup. A gRPC worker discovered later is never asked to fetch.
- `kv_aware` policies created from a worker's `policy` label get no planner; peer fetch covers the main policy only. Those workers are registered without KV discovery, so they have no cache identity to plan with.

## Upgrading

Configuration files and command lines need no change. `peer_fetch` is optional, an absent block means `off`, and `off` is not written back out, so existing YAML and JSON load and serialize as before.

Rust code that links this crate has one small change, because `peer_fetch` is a new field of the public `config::PolicyConfig::KvAware` variant:

- A struct literal must name the field. `peer_fetch: None` keeps today's behavior:

  ```rust
  PolicyConfig::KvAware {
      router_temperature: 0.0,
      // ... the fields you already set ...
      peer_fetch: None,
  }
  ```

- A pattern that lists every field needs `peer_fetch` or a trailing `..`. Patterns that already end in `..` are unaffected, and so is a `match` over the variants, because no variant was added.

This is the same kind of change as the earlier `kv_penalty_*` and `static_kv_event_sources` fields of this variant: the enum is not `#[non_exhaustive]`, so a new field in it has this effect.

## Metrics

| Metric | Labels | Meaning |
|---|---|---|
| `vllm_router_peer_fetch_plans_total` | `outcome` | One per selection: `planned` or a skip label from the tables above |
| `vllm_router_peer_fetch_requests_total` | `outcome` | Active mode only, one per planned request (the source-level labels only when no planned source could be granted, and then the best-ranked source's): `sent`, `grpc_destination`, `registration_changed`, `no_peer_endpoint`, `untrusted_endpoint`, `inflight_cap`, `client_params_present`, `prompt_logprobs`, `invalid_body` |
| `vllm_router_peer_fetch_estimated_saved_ms` | none | `saved_ms` of each planned transfer (the best-ranked source's) |
| `vllm_router_peer_fetch_estimated_cost_ms` | `path` = `fetch` or `wait` | Both estimates, for the peer whose outcome is reported (the best-ranked source when planned); peers that reach the cost rule and are passed over leave no sample |
| `vllm_router_peer_fetch_enabled` | none | Gauge: 1 while the kill switch lets active-mode policies fetch, 0 while it stops them. Set at startup when the main policy is in active mode, and on each successful `POST /peer_fetch` |
