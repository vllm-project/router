# Load Balancing Policies

The vLLM Router supports multiple load balancing policies for distributing requests across backend workers. Each policy is designed for different use cases and can be configured based on your deployment requirements.

Worker URLs may be `http(s)://` or `grpc://`. Examples below use HTTP;
the policy is the same for `grpc://host:port`.

## Available Policies

| Policy | Best For | Session Affinity | Load Aware |
|--------|----------|------------------|------------|
| `round_robin` | General purpose, even distribution | No | No |
| `random` | Simple deployments | No | No |
| `consistent_hash` | Multi-turn conversations, KV cache reuse | Yes | No |
| `power_of_two` | Load-sensitive workloads | No | Yes |
| `cache_aware` | Prefix caching optimization | Yes (cache-based) | Yes |
| `kv_aware` | KV reuse and stage-aware load scoring | Optional | Yes |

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
- Skips unhealthy workers automatically
- Simple and predictable distribution
- No session affinity (each request may go to a different worker)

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
- No session affinity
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
2. Query their current load (pending requests)
3. Route to the worker with lower load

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

HTTP workers that have not prepared token IDs within the shared deadline are routed by load. If busy workers prepare slowly, raise it, for example `--prefix-preparation-timeout-ms 2000`; see the [CLI reference](../cli_reference.md).

### Best For

- Workloads with repeated prompt prefixes (system prompts, few-shot examples)
- When prefix caching is enabled on vLLM workers
- Multi-tenant deployments with distinct prompt patterns

---

## KV Aware

For colocated and P/D prefill routing, `kv_aware` uses worker KV events to
track reusable prefixes and scores remaining prefill work alongside worker load.

See the [KV-aware deployment guide](kv_aware.md) for worker requirements, routing modes and model recipes.

### P/D decode load

Decode ranks workers by logical context tokens, with request count as the fallback when prompt length is unknown. To credit pages already on the Decode GPU, enable KV events on Decode workers. If event discovery is unavailable, supply their addresses with `--pd-kv-events`.

gRPC and HTTP token-ID prompts can receive this credit. HTTP text and chat requests use full context tokens. The decision metric reports `context_tokens_marginal` when the Router can price every candidate, and `context_tokens` when it uses full context tokens.

### Session affinity

Affinity is off by default. Add `--kv-aware-session-affinity-ttl-secs 1800` to retain bindings for 30 minutes of inactivity.

Send the same `x-session-id` header or `session_params.session_id` on each turn; agent metadata and framework session headers take precedence.

In P/D mode, affinity applies only to decode. A busy decoder may be replaced by a less busy one; prefill is selected independently for each request.

Multiple router replicas need ingress stickiness to preserve affinity.

---

## Choosing a Policy

| Workload or routing goal | Recommended policy |
|--------------------------|--------------------|
| Repeated prefixes with compatible worker KV events, when both KV reuse and worker load matter | `kv_aware` |
| Repeated prefixes (for example, a shared system prompt) without compatible worker KV events | `cache_aware` |
| Send requests with the same session ID to the same worker | `consistent_hash` |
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

`grpc://` prefill and decode workers must run vLLM ≥ 0.30.0. The router
warns at startup when a worker reports an older `engine_version`, and
`power_of_two` uses the router's local load counts for them. See
[gRPC P/D disaggregation](../backend/grpc.md#pd-disaggregation).

## Observing a Mooncake Store publisher

Set `VLLM_ROUTER_MOONCAKE_SHADOW_ENDPOINT=tcp://store:5557` when starting the
router to subscribe to one Store master's KV events. Build the master with
`ENABLE_KV_EVENTS=ON`, enable `enable_kv_events` and `kv_events_emit_object_key`,
and point the router at its `kv_events_bind_endpoint`. The observer runs on
its own thread and exports aggregate metrics on the router's Prometheus
endpoint (`--prometheus-port`, default 29000). An empty value leaves the
observer off. Any other value that is not `tcp://HOST:PORT` stops the router
at startup with an error naming the variable. An unreachable endpoint does
not block startup: the observer reports state 0 until the first batch arrives.
It tracks each backend, tenant, opaque object key and medium independently.
A removal from CPU can leave a disk copy, and a tenant clear affects only that
tenant on the named backend.

`vllm_router_mooncake_shadow_copies{medium="cpu"}` and its `disk` counterpart
count copies observed since the last reset. The master supplies neither a
startup snapshot nor replay, so these counts can understate live occupancy.
`vllm_router_mooncake_shadow_state` is 0 before the first batch, 1 while
publishing a partial view, and 2 following invalidation until a fresh batch.
A sequence gap or restart drops earlier observations before applying the next
valid batch. Disconnects, ambiguous batches and capacity overflow also clear
the publisher's state. `vllm_router_mooncake_shadow_invalidations_total{reason}`
counts these resets, one per batch, and `vllm_router_mooncake_shadow_events_total`
counts events in accepted batches.

The view holds at most `VLLM_ROUTER_MOONCAKE_SHADOW_MAX_COPIES` copies across
both media (default 16,384, up to 4,194,304), exported as
`vllm_router_mooncake_shadow_capacity`. vLLM's Mooncake connector stores one
object per block hash and store shard, so at block size 16 the default covers
about 262k tokens of KV. A store that holds more never converges: each batch
that adds a copy past the limit resets the view, `copies` follows a sawtooth,
and `invalidations_total{reason="capacity"}` keeps rising. Raise the limit
until that counter stays flat. Memory grows with the number of copies and the
length of their keys. The observer also accepts 1,024-byte keys, 256-byte scope
fields and 1 MiB per wire frame.

Frames the master drops at its send high-water mark, or a lost tail before the
master goes idle, are not visible until the next batch shows the gap.
`vllm_router_mooncake_shadow_sequence` and
`vllm_router_mooncake_shadow_last_batch_timestamp_seconds` report the last
accepted batch, so the view can be compared with the master's published batch
count and its age measured with `time() - ...timestamp_seconds`.
These observations do not affect worker scores. See the
[Mooncake wire protocol](https://kvcache-ai.github.io/Mooncake/design/conductor/subscriber-guide.html).
