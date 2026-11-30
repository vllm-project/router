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
| `kv_aware` | KV reuse and stage-aware load scoring; optional SMetric TTFT gate | Optional (conditional in SMetric mode) | Yes |
| `smetric` (alias of KV-aware SMetric selection) | Text-based agent workloads with a TTFT budget | Yes (conditional cache affinity) | Yes |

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

Transparent proxy requests count toward worker load while in flight, including open streaming responses.

### Best For

- Workloads with repeated prompt prefixes (system prompts, few-shot examples)
- When prefix caching is enabled on vLLM workers
- Multi-tenant deployments with distinct prompt patterns

---

## SMetric

SMetric balances queued prefill work across workers and reuses a cached prefix only when the reusable-history gate and estimated first-token latency (TTFT) budget allow it. It is available in the Rust `vllm-router` binary for colocated workers and P/D prefill stages (`--policy smetric` or `--policy kv_aware` with `--smetric-config`; the Python launcher does not expose SMetric flags).

### Configuration

```bash
# Colocated HTTP workers
vllm-router --policy smetric \
  --smetric-config examples/configs/smetric.json \
  --worker-urls http://worker1:8000 http://worker2:8000

# Equivalent selection under kv_aware, or as a P/D prefill policy
vllm-router --vllm-pd-disaggregation \
  --prefill http://prefill1:8000 --prefill http://prefill2:8000 \
  --decode http://decode1:8001 --decode-policy kv_aware \
  --prefill-policy kv_aware --smetric-config examples/configs/smetric.json
```

`--smetric-config` reads a standalone JSON object (unknown fields are rejected). Programmatic `RouterConfig` JSON accepts `{"type": "smetric", "config": {...}}`, flattened `{"type": "smetric", "ttft_slo_secs": 1.0, ...}`, or `{"type": "kv_aware", "smetric": {...}}`. Default `kv_aware` flags (`--router-temperature`, `--kv-penalty-*`, and `--kv-aware-session-affinity-ttl-secs`) apply only to default `kv_aware` scoring (including a `kv_aware` P/D decode stage), not to SMetric selection.

### Parameters (`--smetric-config`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ttft_slo_secs` | `0.0` | Base TTFT budget in seconds (`ttft_slo_secs + ttft_slo_secs_per_1k_tokens * L / 1000`, where `L` is prompt length in tokens). Must be nonnegative, with at least one of `ttft_slo_secs` or `ttft_slo_secs_per_1k_tokens` positive. |
| `ttft_slo_secs_per_1k_tokens` | `0.0` | Additional TTFT budget in seconds per 1,000 prompt tokens. Must be nonnegative. |
| `attention_crossover_tokens` | `16384.0` | Context length `L_eq` (in tokens, `0` or `>= 1.0`) where quadratic attention cost equals linear prefill cost (`n + n * (L - n / 2) / L_eq` for `n = max(L - hit, 0)` uncached tokens). Set `0` for a pure linear cost model. |
| `prefill_rate` | `unset` | Optional fixed processing rate in linear-token equivalents per second (`> 0`). Omit to learn a per-worker rolling P90 rate online from streaming/gRPC first-token or P/D prefill latencies; set explicitly for pure non-streaming HTTP deployments. |
| `max_tree_size` | `67108864` (`2^26`) | Character budget per worker per model for the HTTP request-history prefix tree (`> 0`). |
| `eviction_interval_secs` | `30` | Seconds between prefix-tree eviction cycles (`0` disables background eviction). |

### Affinity Gate and Cache State

- **History and turn gate**: Cache affinity applies to text `/v1/chat/completions` (including serialized tool metadata), single-string `/v1/completions`, and tokenized `grpc://` `/v1/completions` when reusable prior prefix history covers at least 50% of the prompt and `skip_reading_prefix_cache` is not set. Sending the `x-session-turn` HTTP header with value `0` or `1` marks the first turn of a session and disables cache affinity even when assistant history is present; integer values greater than `1` (or omitting the header) allow normal history-gated affinity.
- **HTTP workers (colocated and P/D prefill)**: Estimate prompt length as `chars / 4` and track cached prefixes per cache scope inside each model's request-history prefix tree, committing prefixes only after first streamed output or a 2xx completion.
- **gRPC workers (colocated and P/D prefill)**: Reuse KV Events discovery (or static `grpc://` event sources) and prepared token IDs to credit contiguous local GPU blocks in cache group 0 (capped before the final prompt token; non-device tiers and nonempty `cache_salt` requests receive zero prefix credit). Unpinned `grpc://` URLs require single-rank worker metadata or a single-endpoint static source; `@rank` URLs bind to that rank. Unbound `grpc://` workers fall back to the prefix tree on text prompts while still pricing exact prepared token counts.

```bash
vllm-router --policy smetric \
  --smetric-config examples/configs/smetric.json \
  --worker-urls grpc://worker1:50051 grpc://worker2:50051
```

- **Fallback inputs**: Multimodal chat parts, out-of-band multimodal/embedding fields, unrecognized message roles, batched or `suffix` completions, token-ID prompts without bound KV Events, and other endpoints fall back to least-inflight balancing (with round-robin tie-breaking) without updating the prefix tree or online rate samples. Request load is held until completion, error, or cancellation, with separate reservations per retry attempt.

---

## KV Aware

See the [KV-aware deployment guide](kv_aware.md) for worker requirements, routing modes and model recipes. Passing `--smetric-config <file>` enables the SMetric TTFT-gated selection mode described above (in colocated mode or as the P/D prefill policy; HTTP workers use the request-history prefix tree).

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

```
                                    ┌─────────────────────┐
                                    │  Need session       │
                                    │  affinity?          │
                                    └─────────┬───────────┘
                                              │
                              ┌───────────────┴───────────────┐
                              │                               │
                             Yes                              No
                              │                               │
                              ▼                               ▼
                    ┌─────────────────┐             ┌─────────────────┐
                    │  Multi-turn or  │             │  Load-sensitive │
                    │  KV cache reuse?│             │  workload?      │
                    └────────┬────────┘             └────────┬────────┘
                             │                               │
                 ┌───────────┴───────────┐       ┌───────────┴───────────┐
                 │                       │       │                       │
                Yes                      No     Yes                      No
                 │                       │       │                       │
                 ▼                       ▼       ▼                       ▼
        ┌────────────────┐     ┌────────────────┐ ┌────────────────┐ ┌────────────────┐
        │ consistent_hash│     │  cache_aware   │ │  power_of_two  │ │  round_robin   │
        │                │     │                │ │                │ │  or random     │
        └────────────────┘     └────────────────┘ └────────────────┘ └────────────────┘
```

### Quick Reference

| Scenario | Recommended Policy |
|----------|-------------------|
| Chat applications with conversation history | `consistent_hash` |
| Batch inference with no state | `round_robin` |
| Variable request complexity | `power_of_two` |
| Repeated system prompts / few-shot | `cache_aware` |
| Repeated prefixes with worker KV events | `kv_aware` |
| Simple testing / development | `random` |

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
- **Prefill**: Use `consistent_hash` for cache locality
- **Decode**: Inherits the main policy; override with `--decode-policy` (for example `round_robin`)

`grpc://` prefill and decode workers must run vLLM ≥ 0.30.0. The router
warns at startup when a worker reports an older `engine_version`, and
`power_of_two` uses the router's local load counts for them. See
[gRPC P/D disaggregation](../backend/grpc.md#pd-disaggregation).
