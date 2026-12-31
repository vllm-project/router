# Changelog

## Unreleased

- `--least-load-signal tokens` makes a `least_load` P/D prefill stage rank by
  in-flight prompt tokens and, with a prefill session pin, place new sessions by
  them. The default, `requests`, keeps the current routing. See
  [least_load token signal](docs/load_balancing/README.md#least_load-token-signal-pd-prefill).
- `--session-affinity-parent-header <NAME>` lets a new pinned session go to the
  worker of the parent session named in that request header, within a fan-out
  bound. Unset, sessions do not inherit. See
  [parent sessions](docs/load_balancing/README.md#parent-sessions).
- gRPC chat supports parsed tool calls and reasoning in JSON and SSE.
  See [worker requirements](docs/backend/grpc.md#capability-boundaries).
  Rust callers constructing `protocols::spec::Function` literals should
  add `strict: None` to keep the previous tool schema behavior.
- vLLM HTTP P/D with NIXL pull, Mooncake, MooncakeV2 or MoRI-IO now runs a
  `/v1/completions` request with more than one prompt on Decode alone, instead of
  decoding every prompt after the first from the first prompt's KV (#820). NIXL
  push still uses the two-stage handoff. Mooncake and MoRI-IO WRITE can pair
  prompts by `transfer_id` on vLLM 0.36.0 and later; without a version check they
  take Decode-only so older engines cannot share one `transfer_id`. Program turns
  skip Prefill admission for that Decode-only path. A `prompt_embeds`-only body is
  still rejected because `CompletionRequest.prompt` is required.
- `--session-affinity hard` now also pins P/D stages, where it used to be ignored.
  To keep the previous P/D routing, add `--prefill-session-affinity off
  --decode-session-affinity off`. See
  [upgrading a P/D deployment](docs/load_balancing/README.md#upgrading-a-pd-deployment).
- Pinned `cache_aware` turns now count as `outcome="sticky_hit"` in
  `vllm_router_prefix_routing_decisions_total`.
- Registered worker metrics now default to [reusable slots](docs/load_balancing/README.md#worker-metric-labels).
  Use `--worker-metric-label url` for URL dashboards. Late decisions and
  outcomes use `worker="unregistered"` in both modes. KV-aware selections now count.
- Rust callers should set `MetricsConfig.worker_metric_label` or use defaults.
  Pass literal labels to `RouterMetrics` helpers and forward `Worker::load_state()`
  in custom workers to enable per-worker metrics.
- Python validates partial Prometheus settings at startup. Omitted host and
  port default independently to `127.0.0.1` and `29000`.
