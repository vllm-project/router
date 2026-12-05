# Router review checks

Select the rows reached by the changed behavior. Confirm entrypoints, supported
combinations, and documentation in the reviewed revision.

| Change | Where to trace | What to verify |
| --- | --- | --- |
| Configuration, CLI, and Python bindings | `src/main.rs`, `src/config/`, `src/lib.rs`, `py_src/vllm_router/`, and the [CLI reference](../../../../docs/cli_reference.md) | Defaults, validation and error behavior agree from each affected public entrypoint to the runtime config. Check old configs, disabled features, and boundaries. |
| HTTP API and streaming | `src/routers/http/`, `src/backend/`, and `src/protocols/` | Preserve supported fields, headers, status and error semantics. Follow first output, stream termination, and body drop through timeout, retry, and client disconnect. Check whether a retry can happen after output is committed. |
| Worker selection, load, and KV affinity | `src/core/`, `src/policies/`, `src/kv_index/`, and [load balancing docs](../../../../docs/load_balancing/README.md) | Check healthy candidates, empty pools, model and rank identity, add/remove races, and reservation and release. Distinguish a placement hint from actual backend KV evidence. For KV changes, trace freshness, identity, and invalidation to the live consumer. |
| P/D, E/P/D, and gRPC | `src/routers/http/pd_router.rs`, `src/routers/http/pd_types.rs`, `src/backend/`, [E/P/D](../../../../docs/epd.md), and the [gRPC backend contract](../../../../docs/backend/grpc.md) | Trace each changed stage from reservation to dispatch or abort. Check rank and transfer metadata, worker loss, cancellation at the handoff, and cleanup of work reserved for later stages. Verify the affected HTTP or gRPC contract and expected errors for unsupported requests. |
| Program scheduling | `src/program_scheduling/` and the [program scheduling docs](../../../../docs/program_scheduling/README.md) | Check request and program identity, admission, binding, TTL, resume/cancel, and release of state after failure. Check the existing behavior with scheduling disabled. |
| WASM, telemetry, and metrics | `src/wasm_middleware.rs`, `src/metrics.rs`, and `src/otel_http.rs` | Check middleware failure and resource limits on the affected path, metric semantics and cardinality, and handling of prompt or auth data. |

## Choose verification

- Use the current [pre-commit configuration](../../../../.pre-commit-config.yaml),
  [Buildkite jobs](../../../../.buildkite/README.md), and relevant fixtures to
  choose the narrowest checks. Match the Rust features or Python build to the
  affected production path. Start with the relevant unit test and add a focused
  integration check when the change crosses an API, worker, or transport boundary.
  Check CI for the pinned head and distinguish a workflow trigger or label from a
  completed check. Use diff, link, and contract checks for docs-only changes.
- A mock worker can prove router behavior such as placement, request forwarding,
  retries, or cleanup. A claim about physical KV transfer, backend hits, or model
  behavior needs evidence from the matching backend and topology. State exactly
  which cases the available fixture or check covers.
- For performance claims, compare pinned base and head under matching hardware,
  worker topology, router/worker settings, input and output lengths, load,
  warmup, and repetitions. Report commands and results for the metric claimed,
  such as router CPU overhead, TTFT, tail latency, throughput, or worker load
  distribution, with the relevant error or completion counts. Use the
  [Router benchmark docs](../../../../docs/benchmarks/router_overhead.md) or the
  relevant scenario under `tests/python/e2e/perf/`.
