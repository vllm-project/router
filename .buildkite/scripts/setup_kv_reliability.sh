#!/usr/bin/env bash
# Source before the CPU tests to retain diagnostics, then prepare the mock suite.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "source setup_kv_reliability.sh to retain the venv and report handler" >&2
  exit 1
fi

set -euo pipefail

# Clear stale reports while keeping the bind-mounted directory itself.
mkdir -p /tmp/kv-reliability
find /tmp/kv-reliability -mindepth 1 -delete

finish() {
  local status=$?
  trap - EXIT
  # Upload diagnostics directly without pytest's absolute symlinks.
  if find /tmp/kv-reliability -type l -delete &&
    chmod -R a+rX /tmp/kv-reliability; then
    exit "${status}"
  fi
  if ((status == 0)); then
    status=1
  fi
  exit "${status}"
}
trap finish EXIT

prepare_kv_reliability() {
  # Install GDB and the mock dependencies after the general Python tests.
  # shellcheck disable=SC1091
  source .buildkite/scripts/install_packages.sh python-acc
  # Build this checkout with symbols and the debug-only pause helpers for GDB.
  cargo build --bin vllm-router
  install -m 755 target/debug/vllm-router /tmp/venv/bin/vllm-router
}
