# Changelog

## Unreleased

### Breaking changes

- Eight worker and policy metric families now use reusable numeric slots in
  the `worker` label for registered workers. Use the `worker_load_slots` mapping
  from `GET /list_workers` or select `--worker-metric-label url` for URL labels.
  Registries sharing a recorder need URL mode and distinct worker URLs to
  keep registered workers' metrics separate.
  In URL mode, removing a worker retains its last health and circuit breaker
  state. Late decisions and outcomes from replaced or removed instances now
  use `worker="unregistered"` even in URL mode. Engine discovery and the
  separate P/D request, error and occupancy metrics keep URL labels. See the
  [migration guide](docs/load_balancing/README.md#worker-metric-labels).
- Rust callers using `MetricsConfig` struct literals should set
  `worker_metric_label` or use `..Default::default()`.

### Changed

- `vllm_router_policy_decisions_total` now includes KV-aware selections
  with and without a reservation, P/D stage selections, Program prefill and
  single-worker power-of-two picks. P/D health probes do not count.
  Single-worker power-of-two picks also increment `vllm_router_processed_requests_total`.
- `vllm_router_unbound_worker_events_total` counts decisions and outcomes from
  workers missing a registry or discovery binding.
