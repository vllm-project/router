# Changelog

## Unreleased

### Breaking changes

- Eight worker and policy metric families now use reusable numeric slots in
  the `worker` label for registry-backed workers. Update dashboard and alert
  selectors that match their URLs. `GET /list_workers` includes a
  `worker_load_slots` mapping for the same
  Router instance. See the [metric list and migration guide](docs/load_balancing/README.md#worker-metric-labels).
