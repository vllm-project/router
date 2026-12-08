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
  # Return container-created files to the host owner for upload and cleanup.
  if find /tmp/kv-reliability -type l -delete &&
    chown -R --reference=/tmp/kv-reliability /tmp/kv-reliability &&
    chmod -R u+rwX,go+rX /tmp/kv-reliability; then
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
  # The general Python setup has already downloaded this build's release binary.
  ROUTER_BIN="$(pwd)/target/release/vllm-router"
  export ROUTER_BIN
  test -x "${ROUTER_BIN}"
}

prepare_kv_reliability_debug() {
  # Retain the build directory: GDB also needs Cargo's split DWARF files.
  cargo build --bin vllm-router
  ROUTER_BIN="$(pwd)/target/debug/vllm-router"
  export ROUTER_BIN
  test -x "${ROUTER_BIN}"
}
