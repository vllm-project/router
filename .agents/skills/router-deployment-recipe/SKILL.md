---
name: router-deployment-recipe
description: Write or update a reproducible vLLM Router deployment example, serving guide, or capability note. Use when documenting how to launch a Router and its workers, send a representative request, and verify the supported deployment.
---

# Document a Router deployment

## Find the maintained example

Start with the [README](../../../README.md) and the closest owner of the
changed contract, such as [gRPC serving](../../../docs/backend/grpc.md),
[E/P/D](../../../docs/epd.md), [load balancing](../../../docs/load_balancing/README.md),
or an existing [example](../../../examples/). Extend that source and link to
shared setup. Keep deployment-specific commands and limitations with the
example that needs them.

## Describe the deployment that actually runs

1. State the endpoint, model and worker backend version, Router revision or
   release, and expected request and output. Identify the Router entrypoint
   (native binary, Python launcher, or Python API), then check every flag
   against the [CLI reference](../../../docs/cli_reference.md) and that
   entrypoint's implementation. Give the effective flags and environment
   settings, including defaults that change dispatch or behavior.
2. Show which worker each command starts and which address the client calls.
   Distinguish client HTTP, Router-to-worker HTTP or gRPC, and any connector
   traffic. Name the roles, worker counts, relevant DP/TP ranks, discovery mode,
   hardware, and connector direction or endpoint mapping when they affect the
   example. For E/P/D, distinguish the E→P or E→PD embedding handoff from P→D KV
   transfer.
3. Give startup order, the relevant readiness check, and one complete public
   request. Use clearly named placeholders for hosts, paths, and credentials.
   Describe an observable result such as the status and essential JSON fields
   for buffered output or stream events, first payload, and completion signal.
   For media input, use a minimal shareable asset, state the supported input
   form, and identify what it exercises. Where relevant, show what happens with
   the feature disabled or an unsupported input.

## State what was verified

- Use the nearest existing validation fixture, such as the [P/D test
  guide](../../../tests/python/e2e/pd_disagg_vllm/README.md). Record the command,
  observed result, and environment for each exercised deployment, including the
  actual version, protocol, connector, topology, and response mode.
- Distinguish an inspected configuration, a startup or health check, a
  successful request, and an observed transfer or backend behavior. Label
  unrun combinations as configuration-only or untested, as applicable. A
  Router mock can establish forwarding or metadata behavior. Claims about a
  real deployment need evidence from that backend and topology.
- Check changed links, consistency between the flags and request, and any
  existing CLI or feature documentation affected by the change. Keep the
  validation result next to the example so readers can see its scope.
