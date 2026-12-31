# Load Balancing Policies

The vLLM Router supports multiple load balancing policies for distributing requests across backend workers. Each policy is designed for different use cases and can be configured based on your deployment requirements.

Worker URLs may be `http(s)://` or `grpc://`. Examples below use HTTP;
the policy is the same for `grpc://host:port`.

## Worker metric labels

By default, registered workers use reusable numeric labels. Look up the current
mapping in `GET /list_workers`. For example, `"worker_load_slots":{"http://a:8000":0}`
identifies `http://a:8000` as `vllm_router_worker_load{worker="0"}`.

- For dashboards keyed by URL, start Router with `--worker-metric-label url`.
  Registries sharing a recorder need URL mode and distinct worker URLs.
- After removal, slots can be reused and counters continue accumulating.
  Exclude vacant slots from health aggregates with
  `sum(vllm_router_worker_health == vllm_router_worker_health)` to filter out `NaN`.
- URL mode retains the last health and breaker values. In either mode, late
  decisions and outcomes from retired workers use `worker="unregistered"`.
  Engine-discovered P/D workers keep URL labels.

## Available Policies

| Policy | Best For | Session Affinity | Load Aware |
|--------|----------|------------------|------------|
| `round_robin` | General purpose, even distribution | With `--session-affinity hard` or `soft` | No |
| `random` | Simple deployments | With `--session-affinity hard` or `soft` | No |
| `consistent_hash` | Multi-turn conversations, KV cache reuse | Yes | No |
| `power_of_two` | Load-sensitive workloads | With `--session-affinity hard` or `soft` | Yes |
| `cache_aware` | Prefix caching optimization | Yes (cache-based); `--session-affinity hard` or `soft` holds the session worker while the pin holds | Yes |
| `kv_aware` | KV reuse and stage-aware load scoring | Optional | Yes |

`--session-affinity` defaults to `off`. See [Session pin](#session-pin).

---

## Consistent Hash

The `consistent_hash` policy routes requests with the same session/user identifier to the same backend worker. This is essential for:

- **Multi-turn conversations**: Ensures conversation history stays on the same worker
- **KV cache reuse**: Maximizes cache hits by routing related requests together
- **Session affinity**: Maintains user-specific state on a single worker

### Configuration

```bash
# Using CLI
vllm-router --policy consistent_hash --worker-urls http://worker1:8000,http://worker2:8000

# Using Python
from vllm_router import Router
router = Router(
    policy="consistent_hash",
    worker_urls=["http://worker1:8000", "http://worker2:8000"]
)
```

### Hash Key Priority

The consistent hash policy extracts a routing key in the following priority order:

| Priority | Source | Header/Field | Example |
|----------|--------|--------------|---------|
| 1 | HTTP Header | `X-Session-ID` | `X-Session-ID: session-abc-123` |
| 2 | HTTP Header | `X-User-ID` | `X-User-ID: user-456` |
| 3 | HTTP Header | `X-Tenant-ID` | `X-Tenant-ID: tenant-xyz` |
| 4 | HTTP Header | `X-Request-ID` | `X-Request-ID: req-789` |
| 5 | HTTP Header | `X-Correlation-ID` | `X-Correlation-ID: corr-001` |
| 6 | HTTP Header | `X-Trace-ID` | `X-Trace-ID: trace-002` |
| 7 | Request Body | `session_params.session_id` | `{"session_params": {"session_id": "..."}}` |
| 8 | Request Body | `user` | `{"user": "..."}` (OpenAI format) |
| 9 | Request Body | `session_id` | `{"session_id": "..."}` (legacy) |
| 10 | Request Body | `user_id` | `{"user_id": "..."}` (legacy) |
| 11 | Fallback | Request body hash | Hash of entire request body |

### Usage Examples

#### Recommended: Using HTTP Headers

HTTP headers are the **recommended approach** for session affinity because:
- No JSON body parsing required (faster routing)
- Works with any request format
- Compatible with standard infrastructure tools (Nginx, Envoy, K8s Ingress)

```bash
# Using X-Session-ID header (recommended)
curl -X POST http://router:8000/v1/chat/completions \
  -H "X-Session-ID: conversation-12345" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-3",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'

# Using X-User-ID header for user-based routing
curl -X POST http://router:8000/v1/chat/completions \
  -H "X-User-ID: user-67890" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-3",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

#### Alternative: Using Request Body

For backward compatibility, you can also include session information in the request body:

```bash
# Using session_params.session_id in body
curl -X POST http://router:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-3",
    "session_params": {"session_id": "conversation-12345"},
    "messages": [{"role": "user", "content": "Hello!"}]
  }'

# Using OpenAI user field
curl -X POST http://router:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-3",
    "user": "user-67890",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### Behavior

- **Consistency**: Same session ID always routes to the same worker
- **Unhealthy fallback**: If the target worker is unhealthy, falls back to the first healthy worker
- **Virtual nodes**: Uses 160 virtual nodes per worker for even distribution
- **DP-aware routing**: Supports data-parallel worker URLs (e.g., `http://worker:8000@0`)

---

## Round Robin

The `round_robin` policy distributes requests evenly across all healthy workers in sequential order.

### Configuration

```bash
vllm-router --policy round_robin --worker-urls http://worker1:8000,http://worker2:8000
```

### Behavior

- Cycles through workers: worker1 → worker2 → worker3 → worker1 → ...
- With `--enable-igw`, cycles through each model's regular workers independently
- Skips unhealthy workers automatically
- Simple and predictable distribution
- Each request may go to a different worker unless `--session-affinity hard` or `soft` pins a returning session

### Best For

- Stateless workloads
- Single-turn requests
- When even distribution is more important than cache locality

---

## Random

The `random` policy selects a random healthy worker for each request.

### Configuration

```bash
vllm-router --policy random --worker-urls http://worker1:8000,http://worker2:8000
```

### Behavior

- Uniform random selection among healthy workers
- A new request may go to a different worker unless `--session-affinity hard` or `soft` pins a returning session
- Statistically even distribution over many requests

### Best For

- Simple deployments
- When you want to avoid any sequential patterns
- Testing and development

---

## Power of Two Choices

The `power_of_two` policy randomly selects two workers and routes to the one with lower load. This provides good load distribution with minimal coordination overhead.

### Configuration

```bash
vllm-router --policy power_of_two --worker-urls http://worker1:8000,http://worker2:8000,http://worker3:8000
```

### Behavior

1. Randomly pick two healthy workers
2. Score each by worker-reported load plus requests admitted since that sample
3. Route to the worker with lower load
4. With `--session-affinity hard` or `soft`, a returning session stays on the worker that first served it while the pin holds

Worker-reported load is vLLM `GET /load` (`server_load`). Stock vLLM returns
`{"server_load": 0}` unless each HTTP worker is started with
`--enable-server-load-tracking`. The router discards an all-zero poll and
uses its local in-flight counts. With tracking enabled, `server_load`
already includes this router's in-flight requests, so the score adds only
the later local delta (not the full local counter). Ranked DP URLs still
add the per-rank local counter to the node-wide sample. `grpc://` workers
have no `/load`; they use local counts only.

### Best For

- Load-sensitive workloads
- When request processing times vary significantly
- Avoiding hot spots without full load tracking overhead

### Note

Requires at least 2 workers. With only 1 worker, behaves like direct routing.

---

## Cache Aware

The `cache_aware` policy optimizes for prefix caching by maintaining an approximate radix tree of request prefixes per worker.

### Configuration

```bash
vllm-router --policy cache_aware \
  --cache-threshold 0.5 \
  --balance-abs-threshold 32 \
  --balance-rel-threshold 1.1 \
  --worker-urls http://worker1:8000,http://worker2:8000
```

### Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `cache_threshold` | 0.5 | Minimum prefix match ratio over the full input |
| `balance_abs_threshold` | 32 | Absolute load difference threshold for load balancing |
| `balance_rel_threshold` | 1.1 | Relative load ratio threshold for load balancing |
| `eviction_interval_secs` | 30 | Interval for cache eviction |
| `max_tree_size` | 33,554,432 (`2^25`) | Character budget per worker per model |

Trees are trimmed to `max_tree_size` during periodic eviction and may grow beyond it between cycles. This character budget is not a memory limit; actual memory usage also includes tree overhead and scales with the number of workers and models.

### Behavior

1. **Balanced mode** (when load is even):
   - Find worker with highest prefix match for the request
   - If match rate > `cache_threshold`: route to that worker (cache hit)
   - Otherwise: route to worker with lowest load

2. **Imbalanced mode** (when load is skewed):
   - Route to worker with lowest load (shortest queue)
   - Still updates the tree to maintain cache state

If several candidate workers have the same lowest load, the policy picks one of them uniformly at random.

With `--session-affinity hard` or `soft`, a returning session stays on the worker that first served it while the pin holds, even when a later prompt's prefix lives on another worker. The sticky hit records that prompt in the cache tree and does not rerank. A new session is still placed by prefix match and load.

HTTP workers that have not prepared token IDs within the shared deadline are routed by load. If busy workers prepare slowly, raise it, for example `--prefix-preparation-timeout-ms 2000`; see the [CLI reference](../cli_reference.md).

For native HTTP `POST /v1/chat/completions` with function tools, `cache_aware` can
keep text-prefix affinity for text-only conversations when workers cannot provide
prompt tokens. This fallback is disabled when session affinity is on, when a
client `Authorization` header is forwarded, or when `--api-key` is configured.
It does not apply to transparent-proxy or Responses traffic, LoRA, multimodal
inputs, or prompt modifiers such as `truncate_prompt_tokens`. Affinity is learned
only after a successful response, including a successful retry.

### Best For

- Workloads with repeated prompt prefixes (system prompts, few-shot examples)
- When prefix caching is enabled on vLLM workers
- Multi-tenant deployments with distinct prompt patterns

---

## KV Aware

For colocated and P/D prefill routing, `kv_aware` uses worker KV events to
track reusable prefixes and scores remaining prefill work alongside worker load.

For colocated gRPC pools, add `--enable-prefill-progress` to workers using
the vLLM Rust frontend. Expected minimum versions are vLLM Router 0.2.0
and vLLM 0.37.0. Without reports, Router keeps its initial estimate.

See the [KV-aware deployment guide](kv_aware.md) for worker requirements, routing modes and model recipes.

### P/D decode load

Decode ranks workers by logical context tokens, with request count as the fallback when prompt length is unknown. To credit pages already on the Decode GPU, enable KV events on Decode workers. If event discovery is unavailable, supply their addresses with `--pd-kv-events`.

gRPC and HTTP token-ID prompts can receive this credit. HTTP text and chat requests use full context tokens. The decision metric reports `context_tokens_marginal` when the Router can price every candidate, and `context_tokens` when it uses full context tokens.

### Session affinity

Affinity is off by default. Add `--kv-aware-session-affinity-ttl-secs 1800` to retain bindings for 30 minutes of inactivity.

Send the same `x-session-id` header or `session_params.session_id` on each turn; agent metadata and framework session headers take precedence.

In P/D mode, affinity applies only to decode. A busy decoder may be replaced by a less busy one; prefill is selected independently for each request.

`--session-affinity hard` or `soft` does not apply to `kv_aware`. That policy keeps this decode affinity and logs a warning if the pin is also requested.

Multiple router replicas need ingress stickiness to preserve affinity.

---

## Session pin

`--session-affinity hard` keeps a returning session on the worker that first served it. `--session-affinity soft` keeps that pin while its load is below `ceil((sum(load)+1)/n)` and otherwise places again with `--policy`. The sum and `n` cover the healthy workers this request can still use. The default is `off`, which leaves every request to `--policy`.

```bash
vllm-router --policy round_robin --session-affinity hard \
  --worker-urls http://worker1:8000,http://worker2:8000
```

Send the same session id on each turn. The pin uses the first one it finds:

1. Body `vllm_xargs.agentic_context`, then `agent_hint.session_id`
2. A session header: `X-Claude-Code-Session-ID`, `Session-ID`, `X-DeepSeek-Harness-Session-ID`, or `X-Session-ID`
3. Body `session_params.session_id`, then `session_id`

A session is pinned per model. An agent or thread id sent with the session (`X-Claude-Code-Agent-ID`, `Thread-ID`) gets its own pin. User, tenant, request, correlation, and trace ids do not create a pin, although `consistent_hash` hashes some of them.

| Request | Placement |
|---------|-----------|
| First turn of a session | `--policy` picks the worker, and the pin binds to it |
| First turn of a session that names a live parent session | The parent's worker, within a fan-out bound; see [parent sessions](#parent-sessions) |
| Later turn, `hard` | The pinned worker, whatever its load |
| Later turn, `soft`, pin below fair share | The pinned worker |
| Later turn, `soft`, pin at or above fair share | `--policy` places again; the pin moves if that pick leaves the worker |
| Later turn after the pin expired, or after its worker became unhealthy or left | `--policy` picks again, and the pin moves |
| Retry of a failed turn, regular router | Another worker when one is healthy; the pin stays where it was |
| No session id | `--policy`; no pin is created |

A pin expires after `--session-affinity-ttl-secs` without a request (default `7200`). A worker that is removed and registered again is a new worker, so it starts without pins.

### Which policies take the pin

| Policy | With `--session-affinity hard` or `soft` |
|--------|--------------------------------|
| `random`, `round_robin`, `power_of_two` | The policy places new sessions |
| `least_load` | New sessions go to the worker with the fewest live pins; with [`--least-load-signal tokens`](#least_load-token-signal-pd-prefill), a P/D prefill stage places them by in-flight prompt tokens |
| `cache_aware` | Prefix match and load place new sessions. A later turn does not rerank, and its prompt is still recorded on the pinned worker |
| `kv_aware`, `sticky_least_loaded`, `consistent_hash`, `rendezvous_hash` | The policy keeps its own placement. The router logs a warning and leaves the pin off |

OpenAI mode logs a warning and leaves the pin off.

### Prefill and decode

In P/D, each stage has its own pin, and the stage's own policy decides whether it applies. Both stages inherit `--session-affinity` and `--session-affinity-ttl-secs`. A stage flag overrides one stage:

| Launch line | Prefill pin | Decode pin |
|-------------|-------------|------------|
| no session flag | off | off |
| `--session-affinity hard` | hard | hard |
| `--session-affinity soft` | soft | soft |
| `--session-affinity hard --prefill-session-affinity off` | off | hard |
| `--decode-session-affinity soft` | off | soft |

```bash
vllm-router --vllm-pd-disaggregation \
  --prefill http://prefill1:8000 --prefill http://prefill2:8000 \
  --decode http://decode1:8000 --decode http://decode2:8000 \
  --policy round_robin --session-affinity hard
```

`--prefill-session-affinity-ttl-secs` and `--decode-session-affinity-ttl-secs` override the idle timeout of one stage. At startup the router logs each stage whose pin is on, with its policy and timeout. It warns about a stage flag that has no effect: a TTL for a stage whose pin is off, or any stage flag without `--vllm-pd-disaggregation` or `--enable-igw`.

- With `--enable-igw`, the same flags cover both routers: `--session-affinity` pins regular models, and P/D models follow the stage rules above.
- [`--pd-pair`](kv_aware.md) requires `kv_aware` prefill, which does not take the pin. A decode pin moves when the pinned worker is not a peer of the chosen prefill worker.
- P/D does not retry a failed turn on another worker. The pin stays on a worker that returns errors until that worker is marked unhealthy or leaves. A worker found through `--vllm-discovery-address` is not health-checked by the router, so its pins stay until they expire or it leaves discovery.
- A turn that Program scheduling takes is never pinned.
- Encoder requests are never pinned.
- [Prefill bypass](kv_aware.md#prefill-bypass) requires `kv_aware` decode, which keeps its own decode affinity.

#### Upgrading a P/D deployment

Earlier builds that accept `--session-affinity` ignore it in P/D, with a warning except under `--enable-igw`. The flag now pins both stages. If a P/D or IGW launch line already passes `--session-affinity hard`, choose one:

- Keep it, to pin both stages.
- Add `--prefill-session-affinity off --decode-session-affinity off`, to keep the previous routing. Without `--enable-igw` you can remove the flag instead; with it, removing the flag also unpins regular models.

#### least_load token signal (P/D prefill)

In long multi-turn P/D traffic, sessions differ greatly in prompt size, so the number of requests or sessions on a prefill worker says little about the prefill queued on it. `--least-load-signal tokens` (default `requests`) makes a `least_load` prefill stage rank its candidates by in-flight prompt tokens:

```bash
vllm-router --vllm-pd-disaggregation \
  --prefill http://prefill1:8000 --prefill http://prefill2:8000 \
  --decode http://decode1:8000 --decode http://decode2:8000 \
  --prefill-policy least_load --least-load-signal tokens \
  --prefill-session-affinity hard
```

- A candidate's load is the prompt tokens charged to requests still in prefill there, plus 512 per such request. While any candidate holds a request of unknown size, the stage compares request counts instead.
- With a prefill pin, a returning session stays on its worker, and a new session goes to the candidate with the fewest prompt tokens instead of the fewest pins. A `soft` pin computes its fair share from the same token loads: it holds while its worker is below that share, and otherwise the stage places the turn again by tokens.
- Each prefill is charged its prompt: the rendered prompt when P/D admission renders it, else an estimate from the request body (4 bytes a token). A new or re-placed session is charged its whole prompt. A sticky hit is charged only what its body grew by since the session's previous request: the pin keeps 1 KiB block hashes of that body, and only the leading blocks the new body matches are credited. A request that skips the prefix cache (`skip_reading_prefix_cache`, or prompt scoring) is charged its whole prompt. A request that never runs prefill (a `/v1/completions` request with several prompts that vLLM P/D runs on Decode alone, a prefill bypass, or a request that fails before it is sent to the prefill worker, such as a refused gRPC capability check or a failed encoder stage) leaves the pin's body as it was, so the next sticky hit is not credited a prefix the prefill worker never computed.
- The flag needs `--vllm-pd-disaggregation` with a `least_load` prefill policy (`--prefill-policy least_load`, or `--policy least_load` without a prefill override). Other stages keep request counts.

### Parent sessions

An agent's sub-agents usually start with their parent's prompt, which is already in the prefix cache of the parent's worker. `--session-affinity-parent-header` names a request header that carries the parent's session id. The first turn of a session that names a live parent goes to the parent's worker instead of `--policy`:

```bash
vllm-router --policy least_load --session-affinity hard \
  --session-affinity-parent-header X-Parent-Session-ID \
  --worker-urls http://worker1:8000,http://worker2:8000
```

- The header carries the parent's session id: the value of its session header, `agent_hint.session_id` or body `session_id`, or for `agentic_context` its `task_id` or `program_id`. The id also covers the parent's `id:*` agents. The parent must use the same identity source and model as the child. Of the parent's live pins, the most recently used one counts.
- The child goes to the parent's worker only while that worker holds at most the fewest pins of any healthy worker plus `max(1, 10% of their mean)`, so a large fan-out cannot pile onto one worker. With a `soft` pin, the worker must also be below the fair share, as for a sticky hit. Otherwise `--policy` places it.
- The child gets its own pin and idle timeout, and its turns do not keep the parent's pin alive. It keeps its worker after the parent ends.
- Only a first turn inherits. A session that is already pinned follows its own pin (`hard` or `soft`), and one whose worker became unhealthy or left is placed again by `--policy`. A request without a session id, or whose parent is unknown, expired, or on an unhealthy worker, is placed as usual.
- In P/D, each stage whose pin is on inherits on its own. With [`--least-load-signal tokens`](#least_load-token-signal-pd-prefill), the prefill stage charges an inherited turn its whole prompt, and places new sessions that do not inherit by prompt tokens.
- An inherited placement records its prompt with the policy as a sticky hit does: `cache_aware` learns the child's prefix on that worker and counts the turn as `outcome="sticky_hit"`.
- Unset, the default, no session inherits. The router warns at startup when the header is set but no session pin is on.

### Metrics

A pinned turn counts in the same worker metrics as a policy decision, under the same [worker label](#worker-metric-labels). Two series show sticky hits:

| Series | Counts |
|--------|--------|
| `vllm_router_pd_affinity_decisions_total{stage="decode",outcome="sticky_hit"}` | P/D decode turns served by a pin |
| `vllm_router_prefix_routing_decisions_total{policy="cache_aware",outcome="sticky_hit"}` | `cache_aware` turns served by a pin. `stage` is `regular`, `prefill`, or `decode` |

See the [CLI reference](../cli_reference.md) for every flag.

---

## Choosing a Policy

| Workload or routing goal | Recommended policy |
|--------------------------|--------------------|
| Repeated prefixes with compatible worker KV events, when both KV reuse and worker load matter | `kv_aware` |
| Repeated prefixes (for example, a shared system prompt) without compatible worker KV events | `cache_aware` |
| Send requests with the same session ID to the same worker | `consistent_hash`, or `--session-affinity hard` or `soft` with a stateless policy |
| Uneven worker load, such as when request complexity varies | `power_of_two` |
| Even request counts across workers for stateless workloads such as batch inference | `round_robin` |
| Uniform random worker selection for simple testing or development | `random` |

---

## PD (Prefill-Decode) Mode

In prefill-decode disaggregated mode, you can configure separate policies for prefill and decode workers:

```bash
vllm-router \
  --mode pd \
  --prefill-policy consistent_hash \
  --decode-policy round_robin \
  --prefill-workers http://prefill1:8000,http://prefill2:8000 \
  --decode-workers http://decode1:8000,http://decode2:8000
```

This allows optimizing each stage independently:
- **Prefill**: Use `consistent_hash` for cache locality or
  [`kv_aware`](#kv-aware) for event-based prefix reuse.
- **Decode**: Inherits the main policy. Override it with `--decode-policy`
  (for example, `round_robin` or [`kv_aware`](#pd-decode-load)).
- **Session pin**: `--session-affinity hard` or `soft` pins both stages. A stage flag
  can pin only prefill or only decode. See [Session pin](#session-pin).

`grpc://` prefill and decode workers must run vLLM ≥ 0.30.0. The router
warns at startup when a worker reports an older `engine_version`, and
`power_of_two` uses the router's local load counts for them. See
[gRPC P/D disaggregation](../backend/grpc.md#pd-disaggregation).

### Prefill progress

In [gRPC P/D](kv_aware.md#grpc-pd), the router can use each worker's
remaining prefill tokens to route new requests.

**Expected minimum versions** are vLLM Router 0.2.0 and vLLM 0.37.0.

1. Start the router with `--prefill-policy kv_aware`.
2. Add `--enable-prefill-progress` to each prefill worker's `vllm serve`
   command. With `vllm-rs serve`, put the flag after `--`.

Reporting is off by default. If a worker sends no updates, the router keeps
its initial estimate for that request. HTTP workers do not report progress.
