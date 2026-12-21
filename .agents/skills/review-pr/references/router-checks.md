# Router review checks

Select the rows reached by the changed behavior. Confirm entrypoints, supported
combinations, and documentation in the reviewed revision.
Use [router-serving-pipeline](../../router-serving-pipeline/SKILL.md) to trace a
change through request admission, stage handoff, streaming, or terminal cleanup.

| Change | Where to trace | What to verify |
| --- | --- | --- |
| Configuration, CLI, and Python bindings | `src/main.rs`, `src/config/`, `src/lib.rs`, `py_src/vllm_router/`, and the [CLI reference](../../../../docs/cli_reference.md) | Trace defaults, validation, and effective settings from each public entrypoint. Check old configs and disabled features. For changed numeric rules, test inclusive bounds, NaN, or infinities where applicable at the actual entrypoint. |
| HTTP API and streaming | `src/routers/http/`, `src/routers/header_utils.rs`, `src/backend/`, and `src/protocols/` | Check forwarding of fields, bodies, headers, and status in both affected buffered and streaming paths. Follow SSE termination and body drop through timeout, retry, and disconnect. Verify whether load or scheduling state is released exactly once and whether a retry can occur after output has reached the caller. |
| Worker selection, load, and KV affinity | `src/core/`, `src/policies/`, `src/kv_index/`, `src/service_discovery.rs`, and [load balancing docs](../../../../docs/load_balancing/README.md) | Check healthy candidates, empty pools, model and rank identity, add/remove races, and reservation and release. When selection or accounting changes, inspect lock scope, fairness, and hot-path overhead. Use the [KV-aware skill](../../router-kv-aware/SKILL.md) to trace event freshness and compare placement with worker KV reuse. |
| Router L0/L1 tokenization caches | `src/backend/frontend.rs`, `src/backend/encode_cache.rs`, and `src/backend/l1_encode_cache/` | Follow rendered input into the enabled cache and compare token IDs with a full encode. Use the [tokenizer cache skill](../../router-tokenizer-cache/SKILL.md) for eligibility, bypasses, counters, and benchmarks. |
| P/D, E/P/D, and gRPC | `src/routers/http/pd_router.rs`, `src/routers/http/pd_types.rs`, `src/backend/`, [E/P/D](../../../../docs/epd.md), and the [gRPC backend contract](../../../../docs/backend/grpc.md) | Trace reservation, handoff, dispatch, and abort for each affected stage, including worker loss and cleanup. For transport changes, check pool scheme, health, tokenization, and the documented error for unsupported fields. Inspect vLLM and proto dependency pins when changing the wire format. |
| Program scheduling | `src/program_scheduling/` and the [program scheduling docs](../../../../docs/program_scheduling/README.md) | Check request and program identity, admission capacity, binding, TTL, resume/cancel, and release of state after failure. Check when placement commits accounting and what happens with scheduling disabled. |
| WASM, telemetry, and metrics | `src/wasm_middleware.rs`, `wit/`, `src/metrics.rs`, and `src/otel_http.rs` | Check middleware attachment, failure, resource bounds and cleanup, metric semantics and cardinality, and handling of prompt or auth data. |

## Choose verification

- Use the current [pre-commit configuration](../../../../.pre-commit-config.yaml),
  [Buildkite jobs](../../../../.buildkite/README.md), and relevant fixtures to
  choose the narrowest checks. Match the Rust features or Python build to the
  affected production path. Start with the relevant unit test and add a focused
  integration check when the change crosses an API, worker, or transport boundary.
  Check CI for the pinned head and distinguish a workflow trigger or label from a
  completed check. Use diff, link, and contract checks for docs-only changes.
- For example, the current CPU lane uses `cargo test --features cpu,ready`.
  Pick a registered target that exercises the changed path, such as
  `streaming_tests`, `test_epd_failure_timing`, or `grpc_vs_http_e2e`. For changes
  to Python CLI flags, start with `tests/python/unit/test_arg_parser.py`. Check
  fixtures for required binaries, models, backend servers, or hardware. Inspect
  `examples/wasm_middleware/build.sh` when a WASM test needs its component. Use
  [router-test](../../router-test/SKILL.md) to check that a new or changed test
  is selected by the intended CI job.
- A mock worker can prove router behavior such as placement, request forwarding,
  retries, or cleanup. A claim about physical KV transfer, backend hits, or model
  behavior needs evidence from the matching backend and topology. State exactly
  which cases the available fixture or check covers. A numerical boundary model
  can supplement source review when it is clearly identified as a model.
- For deployment or support claims, record the tested backend version, protocol,
  connector, topology, and hardware as applicable. Identify which check reached
  configuration validation, worker readiness, request completion, or actual
  transfer. Check the deployment or CLI docs against the behavior that was shown.
- For performance claims, compare pinned base and head under matching hardware,
  worker topology, router/worker settings, input and output lengths, load,
  warmup, and repetitions. Report commands and results for the metric claimed,
  such as router CPU overhead, TTFT, tail latency, throughput, or worker load
  distribution, with the relevant error or completion counts. Use the
  [Router benchmark docs](../../../../docs/benchmarks/router_overhead.md) or the
  relevant scenario under `tests/python/e2e/perf/`. Use [router-perf-optimization](../../router-perf-optimization/SKILL.md)
  when designing or diagnosing the comparison itself.
