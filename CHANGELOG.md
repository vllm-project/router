# Changelog

## Unreleased

- vLLM HTTP P/D now avoids sharing the first prompt's KV across a
  `/v1/completions` batch (#820). NIXL pull, Mooncake, MooncakeV2 and compatible
  MoRI-IO workers run the batch on Decode alone. Cached NIXL push still uses
  both stages. If the [Decode compatibility checks](docs/backend/route_compatibility.md#batched-completions)
  fail, the router returns HTTP 400. Send one prompt per request in that case.
  Decode-only Program turns skip the Prefill permit and retain their queue deadline.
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
