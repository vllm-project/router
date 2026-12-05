#!/usr/bin/env bash
# Source from the checkout root to prepare the mock reliability job.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "source setup_kv_reliability.sh to retain the venv and report handler" >&2
  exit 1
fi

set -euo pipefail

# Do not upload reports left by an earlier attempt if setup fails.
rm -rf -- target/ci-logs/kv-reliability
rm -f -- target/ci-logs/kv-reliability-diagnostics.tar.gz
mkdir -p target/ci-logs/kv-reliability

finish() {
  local status=$?
  trap - EXIT
  # Archive regular diagnostics without pytest's absolute symlinks.
  if chmod -R a+rX target/ci-logs/kv-reliability && (
    cd target/ci-logs/kv-reliability
    find . -type f -print0 |
      tar --null --no-recursion -czf ../kv-reliability-diagnostics.tar.gz -T -
  ) && chmod a+r target/ci-logs/kv-reliability-diagnostics.tar.gz; then
    exit "${status}"
  fi
  if ((status == 0)); then
    status=1
  fi
  exit "${status}"
}
trap finish EXIT

# Install GDB and the Python dependencies for the mock tests.
# shellcheck disable=SC1091
source .buildkite/scripts/install_packages.sh python-acc
# Build this checkout with symbols and the debug-only pause helpers for GDB.
cargo build --bin vllm-router
install -m 755 target/debug/vllm-router /tmp/venv/bin/vllm-router
