---
name: find-simplifications
description: Find evidence-backed ways to remove unused interfaces, duplicate state, unnecessary abstractions, or data movement in vllm-project/router. Use for Router simplification audits or focused plans to reduce complexity while preserving supported behavior.
---

# Find Router simplifications

Start with the named change or subsystem. For a PR, pin the comparison and keep
the search to the changed behavior and adjacent consumers. Use [review-pr](../review-pr/SKILL.md)
when correctness review is the primary task.

## Trace ownership and consumers

- Find who owns each value or resource from request ingress through route and
  policy selection, worker or transport dispatch, and terminal cleanup. Pay
  particular attention to load reservations, stream bodies, KV identity, and
  later-stage work in P/D and E/P/D.
- Search symbols and indirect consumers. Follow CLI flags and defaults through
  Python bindings, serialized names and route strings, Cargo features, worker
  discovery and registries, and WIT or other wire interfaces when relevant.
  Check the supported contract before treating an absent local caller as proof.
- Compare two paths before merging them. Shared state needs the same owner,
  identity, lifetime, and failure behavior. Check retry, cancellation, worker
  replacement, and partial failure at the boundary where the paths diverge.

## Test each candidate against the current behavior

Look for surfaces that can disappear, state that can have one owner, or copies
and conversions that can be avoided. Prefer existing Router primitives when
they preserve behavior, even if the current code resembles an upstream helper.
Keep a candidate when it reduces API surface, state, data movement, or maintenance
and has a concrete verification. Account for any adapter, compatibility code,
or fixture that would still be needed. For a hot path, check the effect on
allocation and lock scope and use a targeted measurement if the benefit depends
on performance.

Report each supported candidate with the file or symbol, production consumers
checked, what can be removed or shared, and the smallest test or measurement
that protects the behavior. Name a material evidence gap before proposing removal
of a supported path. Zero candidates is a valid result. Make edits only when
the request includes implementation.
