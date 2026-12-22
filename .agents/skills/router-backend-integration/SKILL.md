---
name: router-backend-integration
description: Add or upgrade a worker backend, transport, connector, or worker capability in vllm-project/router. Use for protocol changes, worker-version upgrades, or Router support for a capability exposed by a backend.
---

# Integrate a Router worker backend

## Define the supported combination

Record which endpoint and request forms work, which transport and worker role
serve them, and what clients receive for unsupported combinations. Include the
tested worker version, any known minimum, and connector, hardware, or topology
restrictions.
Check the [gRPC compatibility table](../../../docs/backend/grpc.md#api-compatibility)
and [E/P/D contract](../../../docs/epd.md) for effects on existing deployments.
Treat model runners, quantization, and kernels as worker capabilities. Trace
only the Router-visible configuration, behavior, or evidence they change.

## Follow the integration through Router

- **Admission and lifecycle.** Trace supported schemes through
  [`src/backend/detect.rs`](../../../src/backend/detect.rs),
  [`src/config/validation.rs`](../../../src/config/validation.rs), and the live
  worker-registration path. Check what happens when a worker is added, removed,
  or marked unavailable. Preserve model, stage, and DP-rank boundaries.
- **Wire and public API.** Trace client fields through `src/protocols/`, the
  router backend, and the worker protocol. For gRPC, the key boundaries are
  [`frontend.rs`](../../../src/backend/frontend.rs),
  [`convert.rs`](../../../src/backend/convert.rs), and
  [`grpc.rs`](../../../src/backend/grpc.rs). Check type, optional/default
  semantics, response framing, and error propagation. Return a specific
  unsupported-capability error before dispatch when a request cannot be represented.
- **Version compatibility.** Compare the worker release and its protocol
  definitions with [Cargo.toml](../../../Cargo.toml) and
  [Cargo.lock](../../../Cargo.lock). When changing gRPC dependencies, check the
  `vllm-proto`, tonic/prost, and vLLM frontend pins together for the affected
  wire or tokenization contract. A compatible crate build does not establish
  compatibility with a deployed worker.
- **Handoff.** For separate stages, trace connector metadata and request/rank
  identity across the producer and consumer. Check cleanup on connection
  failure, missing handoff data, and dropped response bodies. Use the
  [pipeline map](../router-serving-pipeline/references/pipelines.md) to identify
  the owners on the affected route. Update the
  [CLI reference](../../../docs/cli_reference.md) and backend docs when changing
  flags, version limits, or supported worker combinations.

## Validate the worker contract

Use a focused adapter or mock worker test for wire fields and error behavior.
The [Router test skill](../router-test/SKILL.md) covers test registration and CI
selection. Then use the smallest real deployment that can demonstrate the new
capability. Record the Router revision, worker build or image, model, transport,
connector, and relevant hardware. Run a request that exercises the feature
and check its terminal response or failure. For an upgrade, compare the same
request against the previous supported worker version when practical. Treat
health and control probes as evidence of reachability or metadata. The gRPC P/D
docs describe an older worker version that passes health but aborts decode on
connector data.

When claiming compatibility across a P/D or E/P/D boundary, exercise the
claimed worker topology and verify generation completes after the actual
handoff. Use the existing [P/D E2E entrypoints](../../../tests/python/e2e/pd_disagg_vllm/README.md)
or the [gRPC P/D integration case](../../../tests/python/integration/test_grpc_pd_disagg.py)
where they match. Report the combinations exercised and any material gaps.
Use [router-deployment-recipe](../router-deployment-recipe/SKILL.md) when adding
or updating the deployment example.
