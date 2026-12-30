---
name: router-serving-pipeline
description: Trace, debug, or extend vLLM Router's request execution and generation response paths. Use for colocated serving, prefill/decode or encoder/prefill/decode handoffs, HTTP or gRPC backends, and streaming completion or cancellation.
---

# Work on Router serving pipelines

Start with one real entrypoint and one supported configuration. Record the Router
and backend revisions, model or tokenizer when it matters, transport, worker
roles and ranks, connector, and whether the client streams. Confirm the effective
settings at startup and the selected path for the request. Use the
[pipeline map](references/pipelines.md) to find the relevant code and fixtures.

## Trace the request and its owner

1. Follow the request from public validation through worker eligibility and
   admission, preparation, dispatch or handoff, output, and terminal cleanup.
   Record the client request ID and how it maps to each attempt, worker, and
   engine request ID. Correlate logs and counters using those identities.
2. At each changed boundary, identify the producer, consumer, payload and
   metadata, and owner of outstanding work. Check when the next stage can
   start and what must happen on a missing handle, rejected request, timeout,
   worker loss, or client disconnect. In overlapping stages, check both legs
   and their release paths independently.
3. Locate the first boundary with unexpected behavior. Distinguish headers
   from first output, partial output from successful completion, and upstream
   termination from client body drop. Verify final framing, finish reason and
   usage for the affected API. Keep a late event from dispatching new work or
   releasing a later attempt's reservation.

## Prove one complete path first

For a new path or mode, first exercise one supported request from the public
entrypoint to its final response using the existing owners and adapters. Check
the default or disabled path where it remains supported. Then add the failure
or cancellation case at the changed boundary before expanding coverage to other
transports, connector modes, or concurrency. When Router owns a capability check,
verify that it rejects unsupported requests before dispatch. For races,
coordinate the fixture at the handoff and exercise concurrent requests when
state could leak between them. Confirm that cleanup leaves the next request
able to run.

Use [router-test](../router-test/SKILL.md) to select and register tests and
[router-perf-optimization](../router-perf-optimization/SKILL.md) for attribution
or performance comparisons. Report the exercised configuration and separate
router dispatch or metadata evidence from physical transfer and worker output.
Use [router-backend-integration](../router-backend-integration/SKILL.md) when the
worker contract changes and [router-deployment-recipe](../router-deployment-recipe/SKILL.md)
when documenting a supported combination.
