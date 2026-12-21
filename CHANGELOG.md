# Changelog

## Unreleased

- Registered worker metrics now default to [reusable slots](docs/load_balancing/README.md#worker-metric-labels).
  Use `--worker-metric-label url` for URL dashboards. Late decisions and
  outcomes use `worker="unregistered"` in both modes. KV-aware selections now count.
- Rust callers should set `MetricsConfig.worker_metric_label` or use defaults.
  Pass literal labels to `RouterMetrics` helpers and forward `Worker::load_state()`
  in custom workers to enable per-worker metrics.
- Python validates partial Prometheus settings at startup. Omitted host and
  port default independently to `127.0.0.1` and `29000`.
