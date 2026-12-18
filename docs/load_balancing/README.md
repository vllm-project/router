# Load Balancing Policies

The vLLM Router supports multiple load balancing policies for distributing requests across backend workers. Each policy is designed for different use cases and can be configured based on your deployment requirements.

Worker URLs may be `http(s)://` or `grpc://`. Examples below use HTTP;
the policy is the same for `grpc://host:port`.

## Worker metric labels

By default (`--worker-metric-label slot`), registered workers use reusable
numeric slots in the `worker` label of the eight metrics below. To use
URLs as labels for registered workers, start Router with
`--worker-metric-label url`. In URL mode, `worker_load_slots` is empty and
each new URL can create new time series.

Each `WorkerRegistry` allocates slots starting at 0. If multiple registries
share a metrics recorder, workers with the same slot share counters and
overwrite each other's gauges. In this setup, create each registry with
`WorkerRegistry::with_metric_label(WorkerMetricLabel::Url)` and use distinct
worker URLs across registries. The label has no registry identifier, so
reusing the same URL in URL mode also combines the two workers' metrics.

| Metric | Other labels | Value |
| --- | --- | --- |
| `vllm_router_worker_load` | — | In-flight load |
| `vllm_router_running_requests` | — | Slot total for HTTP paths that track running requests |
| `vllm_router_worker_health` | — | Worker health |
| `vllm_router_cb_state` | — | Circuit breaker state |
| `vllm_router_cb_outcomes_total` | `outcome` | Circuit breaker outcomes |
| `vllm_router_cb_state_transitions_total` | `from`, `to` | Circuit breaker state transitions |
| `vllm_router_processed_requests_total` | — | Requests counted by placement paths |
| `vllm_router_policy_decisions_total` | `policy` | Router placement decisions |

For example, a response containing
`"worker_load_slots":{"http://worker-a:8000":0}` maps this URL to
`vllm_router_worker_load{worker="0"}`. The response also includes the
existing `urls` list. A slot can point to a different URL after removal, so
retain the mapping alongside historical scrapes if you need URL attribution.
Counters accumulate across slot reuse. Rust callers can get the same snapshot
with `WorkerRegistry::list_with_load_slots()`. A snapshot does not reserve a slot.
Use `Worker::record_policy_decision` and `Worker::record_outcome` for updates
that must stay tied to the current registration.

Replacing a worker at the same URL keeps the old instance's in-flight load
in both load gauges until those requests drain. Only the current instance
publishes health and breaker state. In both modes, decisions and outcomes
recorded after an instance is replaced or removed use `worker="unregistered"`.
Previously, these late events counted toward the old URL. A worker with
neither a registry binding nor discovery metrics uses the same fallback and increments
`vllm_router_unbound_worker_events_total` once per decision or outcome.

Custom Rust `Worker` implementations need `load_state()` for per-worker
metrics in both modes. Wrappers should forward it and the load operations
to the same inner worker. With the default `None`, a registered worker
remains routable and appears in `urls` without a `worker_load_slots` entry.
It publishes no per-worker gauges. Its default decision and outcome methods
use the `unregistered` fallback and increment the unbound counter above.

The Rust `RouterMetrics` helpers `worker_load_key`, `set_worker_load`,
`record_processed_request` and `record_policy_decision` take the literal
`worker` label. They do not resolve URLs. In slot mode, pass the current
slot as a decimal string (e.g. `"0"`). Passing a URL creates a separate series.

Python `Router` now validates the Prometheus configuration at startup even
when only one option is supplied. Omitted `prometheus_host` and
`prometheus_port` default independently to `127.0.0.1` and `29000`.
For example, `prometheus_port=0` fails validation even if the host is omitted.

Removing a worker or dropping its registry sets load and tracked running
requests to zero in both modes.

- **Slot mode** sets health and breaker state to `NaN` so a vacant slot does
  not match `== 0` alerts. Exclude vacant slots before aggregating to avoid
  propagating `NaN`, for example
  `sum(vllm_router_worker_health == vllm_router_worker_health)`.
- **URL mode** keeps the last health and breaker state for the removed URL.
  These values can be stale. Use `GET /list_workers` to check which URLs are
  still registered.

`vllm_router_policy_decisions_total` counts individual policy selections.
P/D can count both prefill and decode. Probes and provisional decode choices
do not count. Program turns use a policy for prefill and a scheduler for
decode. Engine-discovered P/D workers keep URL labels. The separate P/D
request, error and occupancy metrics also keep URL labels in both modes.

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
