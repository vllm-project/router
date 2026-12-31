# vLLM Router
<p align="center">
| <a href="docs/load_balancing/README.md"><b>Documentation</b></a> | <a href="https://deepwiki.com/vllm-project/router"><b>DeepWiki</b></a> | <a href="https://discuss.vllm.ai"><b>User Forum</b></a> | <a href="https://vllm-dev.slack.com/archives/C085AUU43NK"><b>Developer Slack</b></a> | <a href="docs/assets/WeChat.png"><b>WeChat</b></a> |
</p>

A high-performance and light-weight request forwarding system for vLLM large scale deployments, providing advanced load balancing methods and prefill/decode disaggregation support.

### Key Features

- **Core Architecture**: Request routing framework and async processing patterns
- **Load Balancing**: Multiple algorithms (kv-aware, cache-aware, power of two, consistent hashing, random, round robin)
- **Program Scheduling**: Optional Program identity, RequestPool admission, Progress-TTL, and Global Queue placement for agent workloads
- **Prefill-Decode Disaggregation**: Specialized routing for separated processing phases
- **Service Discovery**: Kubernetes-native worker management and health monitoring
- **Enterprise Features**: Circuit breakers, retry logic, metrics collection
- **gRPC workers**: Route to vLLM Rust Inference workers via `grpc://` URLs

## Architecture

![vLLM Router runtime architecture. Clients reach the Axum HTTP API over HTTP. Inside the vLLM Router process: HTTP API (Axum :30000), Router (RouterTrait), service discovery (K8s / ZMQ), policies agent-aware and kv-aware, worker registry, and KV index. Regular, prefill, and decode worker boxes have no protocol caption. Edges: HTTP into the API, route_chat, HTTP or gRPC to regular workers, Stage 1 HTTP or gRPC to prefill workers, Stage 2 HTTP or gRPC to decode workers, and a dashed KV transfer from prefill to decode.](docs/assets/vllm-router-runtime-architecture.png)

## Quick Start

### Prerequisites

**Rust and Cargo:**
```bash
# Install rustup (Rust installer and version manager)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Follow the installation prompts, then reload your shell
source $HOME/.cargo/env

# Verify installation
rustc --version
cargo --version

```

**Python with pip installed:**

### Installation & Basic Usage

#### Rust Binary
```bash
# Build Rust components
cargo build --release
```

#### Python Package

Install from PyPI:

```bash
pip install vllm-router
```

Build from source:
```bash
pip install setuptools-rust wheel build
python -m build
pip install dist/*.whl

# Rebuild & reinstall in one step during development
python -m build && pip install --force-reinstall dist/*.whl
```

### Usage Examples

#### Standard Data Parallelism Routing
```bash
# Launch router with data parallelism (8 replicas per worker URL)
# When data-parallel-size > 1, the router automatically creates DP-aware workers
./target/release/vllm-router \
    --worker-urls http://worker1:8000 http://worker2:8000 \
    --policy consistent_hash \
    --intra-node-data-parallel-size 8

# Alternative: using cargo run
cargo run --release -- \
    --worker-urls http://worker1:8000 http://worker2:8000 \
    --policy consistent_hash \
    --intra-node-data-parallel-size 8

# Alternative: using python launcher
vllm-router \
  --worker-urls http://worker1:8000 http://worker2:8000 \
    --policy consistent_hash \
    --intra-node-data-parallel-size 8
```

#### Optional WASM OnRequest middleware

Load an independently built WASM Component plugin (see `examples/wasm_middleware/` and [RFC #236](https://github.com/vllm-project/router/issues/236)). By default it attaches only to `POST /v1/chat/completions` and fails closed on plugin errors:

```bash
./examples/wasm_middleware/build.sh

./target/release/vllm-router \
    --worker-urls http://localhost:8000 \
    --wasm-middleware ./examples/wasm_middleware/wasm_middleware_example.component.wasm \
    --wasm-middleware-route /v1/chat/completions
```

Additional paths can be attached with repeated `--wasm-middleware-route` flags (must be one of the protected inference routes). Without `--wasm-middleware`, the Router does not initialize Wasmtime.

v0.1 resource / fail-closed defaults on attached routes (not configurable via CLI yet):

- **Input body cap**: `min(10 MiB, --max-payload-size)`. Requests larger than this get **413** before the plugin runs, even if the plugin would only `Continue`. This is intentionally tighter than the Router's default 512 MiB payload limit.
- **Execution deadline**: **100 ms** per invocation (Wasmtime epoch interruption). Deadline / trap failures fail closed with **500**.
- **Queue full**: when the bounded worker queue is saturated, matching requests get **503**.

Prometheus metrics for the WASM runtime are deferred to a later revision.

#### Prefill-Decode Disaggregation

See [Handling HTTP P/D errors](docs/pd_error_handling.md) for what each error
status means and when to retry.

```bash
# When vLLM runs the NIXL connector, prefill/decode URLs are required.
# See a working example in scripts/llama3.1/ folder.
cargo run --release -- \
    --policy consistent_hash \
    --vllm-pd-disaggregation \
    --prefill http://127.0.0.1:8081 \
    --prefill http://127.0.0.1:8082 \
    --decode http://127.0.0.1:8083 \
    --decode http://127.0.0.1:8084 \
    --decode http://127.0.0.1:8085 \
    --decode http://127.0.0.1:8086 \
    --host 127.0.0.1 \
    --port 8090 \
    --intra-node-data-parallel-size 1 \


# When vLLM runs the NCCL connector, ZMQ based discovery is supported.
# See a working example in scripts/install.sh
cargo run --release -- \
    --policy consistent_hash \
    --vllm-pd-disaggregation \
    --vllm-discovery-address 0.0.0.0:30001 \
    --host 0.0.0.0 \
    --port 10001 \
    --prefill-policy consistent_hash \
    --decode-policy consistent_hash

# When vLLM runs the Mooncake connector, pass --kv-connector mooncake.
# The router queries each prefill node's Mooncake bootstrap server at startup
# to learn engine_id per DP rank, and injects transfer_id / remote_bootstrap_addr /
# remote_engine_id into each request's kv_transfer_params for P/D coordination.
cargo run --release -- \
    --policy consistent_hash \
    --vllm-pd-disaggregation \
    --kv-connector mooncake \
    --prefill http://127.0.0.1:8081 \
    --prefill http://127.0.0.1:8082 \
    --decode http://127.0.0.1:8083 \
    --decode http://127.0.0.1:8084 \
    --host 127.0.0.1 \
    --port 8090 \
    --intra-node-data-parallel-size 1
```

## Configuration

### Authentication

Enable bearer-token validation by listing validation URLs (comma-separated) in `.env` via `API_KEY_VALIDATION_URLS` or passing `--api-key-validation-urls`.
When set, all HTTP endpoints require `Authorization: Bearer <token>` and tokens are validated with HTTP 200 responses.

```bash
# .env
API_KEY_VALIDATION_URLS=https://codebase.helmholtz.cloud/api/v4/user

# CLI override
vllm-router --api-key-validation-urls https://codebase.helmholtz.cloud/api/v4/user
```

### Metrics

Prometheus metrics endpoint available at `127.0.0.1:29000` by default.

Request and retry metrics group custom transparent-proxy paths under
`route="unmatched"`. Built-in inference routes such as `/v1/completions` keep
their own labels.

```bash
# Custom metrics configuration
vllm-router \
    --worker-urls http://localhost:8080 http://localhost:8081 \
    --prometheus-host 0.0.0.0 \
    --prometheus-port 9000
```

### Retries and Circuit Breakers

#### Retry Configuration
Retries are enabled by default with exponential backoff and jitter:

```bash
vllm-router \
  --worker-urls http://localhost:8080 http://localhost:8081 \
  --retry-max-retries 3 \
  --retry-initial-backoff-ms 100 \
  --retry-max-backoff-ms 10000 \
  --retry-backoff-multiplier 2.0 \
  --retry-jitter-factor 0.1
```

#### Circuit Breaker Configuration
Circuit breakers protect workers and provide automatic recovery:

```bash
vllm-router \
  --worker-urls http://localhost:8080 http://localhost:8081 \
  --cb-failure-threshold 5 \
  --cb-success-threshold 2 \
  --cb-timeout-duration-secs 30 \
  --cb-window-duration-secs 60
```

**Circuit Breaker State Machine:**
- `Closed` → `Open` after N consecutive failures (failure-threshold)
- `Open` → `HalfOpen` after timeout (timeout-duration-secs)
- `HalfOpen` admits one probe request at a time. While it is in flight:
  - New requests go to other workers, including those the hash policies (`consistent_hash`, `rendezvous_hash`) would send here. If no other worker can take the request, it gets a retryable 503, counted as `circuit_probe_in_flight` in the request error metric.
  - Requests bound to this worker (session pins, KV-aware bindings, sticky sessions) keep their binding and get the same 503. With retries enabled, the typed request path retries on another worker without moving the binding. A soft session pin at or above its fair share is placed again instead.
  - Requests placed by agent-aware program scheduling stay on their scheduled worker and get the 503. A new KV-aware program is not bound to this worker: if no other worker has room for it, it gets the 503 unbound.
- `HalfOpen` → `Closed` after M consecutive successes (success-threshold); a failure returns it to `Open`. Only the probe counts, not older requests that finish while the circuit is half-open. A probe counts when its response body ends. If the client disconnects first, the next request becomes the probe
- A streaming probe has a time limit, `--cb-timeout-duration-secs`, counted from its response headers:
  - It succeeds on the first output that arrives once it has streamed for that long, and fails after that long with no output. It also fails if no response headers arrive within the limit. The client's request goes on either way.
  - Keep the limit above the longest time to first output. If every probe takes longer than that, the circuit reopens each time and the worker stays out. gRPC prefill progress does not count as output.
  - If the client stops reading, the next request can become the probe after twice the limit.
  - A healthy worker that streams answers longer than the limit is back after about success-threshold × `--cb-timeout-duration-secs`.
  - A non-streaming probe is limited only by `--request-timeout-secs`, except that the time limit also covers the response body of requests the router forwards unparsed (the transparent path). With `--epd-config`, the encoder call of a probe, streaming or not, is limited only by `--request-timeout-secs` too, where it runs after the worker is chosen (HTTP workers, and gRPC with Mooncake).

On the regular HTTP router, a 2xx response counts once its body ends: a worker
that breaks a stream partway counts as a failure, a client that disconnects does not. Half-open probes follow the rules above.

**Retry Policy:** Retries on HTTP status codes 408/429/500/502/503/504, with backoff/jitter between attempts.

### Request ID Tracking

Track requests across distributed systems with configurable headers:

```bash
# Use custom request ID headers
vllm-router \
    --worker-urls http://localhost:8080 \
    --request-id-headers x-trace-id x-request-id
```

**Default headers:** `x-request-id`, `x-correlation-id`, `x-trace-id`, `request-id`

### Load Balancing Policies

The router supports multiple load balancing policies:

| Policy | Description | Session Affinity | Use Case |
|--------|-------------|------------------|----------|
| `round_robin` | Sequential distribution across workers | No | General purpose, even distribution |
| `random` | Uniform random selection | No | Simple deployments |
| `consistent_hash` | Routes same session/user to same worker | Yes | Multi-turn chat, KV cache reuse |
| `power_of_two` | Picks least loaded of two random workers | No | Load-sensitive workloads |
| `cache_aware` | Optimizes for prefix cache hits | Yes | Repeated prompts, few-shot |
| [`kv_aware`](docs/load_balancing/kv_aware.md) | Scores observed KV reuse and worker load | Optional | Full and hybrid attention in colocated and P/D deployments |

```bash
# Example: Using consistent_hash with HTTP header for session affinity
curl -X POST http://router:8000/v1/chat/completions \
  -H "X-Session-ID: my-session-123" \
  -H "Content-Type: application/json" \
  -d '{"model": "llama-3", "messages": [{"role": "user", "content": "Hello!"}]}'
```

For detailed configuration options, hash key priorities, and usage examples, see [Load Balancing Documentation](docs/load_balancing/README.md).

For the optional agent metadata contract, scheduling enablement, request-scoped hints, and engine KV-control boundary, see [Program Scheduling](docs/program_scheduling/program-scheduling.md).

For agent and harness integration with workflow-conditioned return-time TTL, see [Agent integration for workflow TTL prediction](docs/program_scheduling/agent-integration.md).

For Program-scoped PD scheduling (D-rank affinity, admission, bounded prefill permits) and warm remote KV reuse with automatic TTL, see [PD Program Scheduling](docs/program_scheduling/pd-program-scheduling.md).

## Advanced Features

### Kubernetes Service Discovery

Automatic worker discovery and management in Kubernetes environments.

#### Basic Service Discovery

```bash
vllm-router \
    --service-discovery \
    --selector app=vllm-worker role=inference \
    --service-discovery-namespace default
```

### Command Line Arguments Reference

See the [complete CLI reference](docs/cli_reference.md) for server and worker
configuration, routing policies, PD disaggregation, Program scheduling, service
discovery, reliability, observability, authentication and middleware options.
It lists types, accepted values, defaults and repeatable arguments separately
for the Rust binary and Python launcher, whose supported options differ.

## Development

For contributor intent and pre-submit self-review, start with
[Contributing](CONTRIBUTING.md).

### gRPC worker backend

`grpc://` workers speak vLLM’s Rust `Inference` API. HTTP workers remain
transparent OpenAI reverse proxies; gRPC workers receive router-rendered
`token_ids` and return a stream that the router adapts back to OpenAI
chat-completion responses.

See [gRPC backend details](docs/backend/grpc.md) for module boundaries,
capability limits, vLLM 0.29 launch notes, tests, and troubleshooting.
Rust gRPC EPD with `Prompt.Media` is documented in [EPD routing](docs/epd.md)
and needs vLLM 0.36.0 or later plus `--epd-config`.

See [Route compatibility](docs/backend/route_compatibility.md) for how each
inference route, including `/v1/messages`, is handled per backend.

Quick local launch:

```bash
./scripts/backend/check_vllm_rs.sh
# then: export VLLM_RS=...
# `vllm-rs serve --grpc-port` is the Rust Inference worker.
# On v0.36, `vllm serve --grpc-port` starts that same server.
# `vllm serve --grpc` is the Python SMG server and is a different API.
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

`--max-num-seqs`, `--max-model-len`, and prefix-cache flags are worker
options. Launch helpers live in [`scripts/backend`](scripts/backend); the
prefix-KV benchmark client lives at
[`benches/backend/bench_prefix_kvhit.py`](benches/backend/bench_prefix_kvhit.py).

### Troubleshooting

**VSCode Rust Analyzer Issues:**
Set `rust-analyzer.linkedProjects` to the absolute path of `Cargo.toml`:

```json
{
  "rust-analyzer.linkedProjects": ["/workspaces/vllm/vllm-router/Cargo.toml"]
}
```

### CI/CD Pipeline

The continuous integration pipeline includes comprehensive testing, benchmarking, and publishing:

#### Build & Test
1. **Build Wheels**: Uses `cibuildwheel` for manylinux x86_64 packages
2. **Build Source Distribution**: Creates source distribution for pip fallback
3. **Rust HTTP Server Benchmarking**: Performance testing of router overhead
4. **Basic Inference Testing**: End-to-end validation through the router
5. **PD Disaggregation Testing**: Benchmark and sanity checks for prefill-decode load balancing

#### Publishing
- **PyPI Publishing**: Wheels and source distributions published when version changes in `pyproject.toml`
- **Container Images**: Docker images published using `/docker/Dockerfile.router`

## Acknowledgement

This project is a fork of [SGLang Model Gateway](https://github.com/sgl-project/sglang/tree/main/sgl-model-gateway), and we would like to explicitly acknowledge and thank the original authors for their work. At this stage, our fork includes only minimal changes to preserve the existing interface and ensure compatibility with vLLM. We anticipate further divergence as we pursue the roadmap we have in mind, which is the reason for creating the fork.
