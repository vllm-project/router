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
- The Rust `RouterMetrics` helpers `worker_load_key`, `set_worker_load`,
  `record_processed_request` and `record_policy_decision` keep their signatures
  but expect the literal `worker` label. Pass the current slot as a string
  in slot mode or the URL in URL mode.
- Custom Rust workers need `Worker::load_state()` for per-worker metrics.
  The default `None` skips gauges and puts counters under `worker="unregistered"`.
- Python `Router` now validates metrics at startup even with a partial
  configuration. The host defaults to `127.0.0.1` and the port to `29000`.
  Setting `prometheus_port=0` without a host now fails validation.

### Changed

- `vllm_router_policy_decisions_total` now includes KV-aware selections
  with and without a reservation, P/D stage selections, Program prefill and
  single-worker power-of-two picks. P/D health probes do not count.
  Single-worker power-of-two picks also increment `vllm_router_processed_requests_total`.
- `vllm_router_unbound_worker_events_total` counts decisions and outcomes from
  workers missing a registry or discovery binding.
