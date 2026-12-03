#!/usr/bin/env bash
# Install the job dependencies and run every Python mock reliability scenario.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Do not upload reports or logs left by an earlier attempt if setup fails.
rm -rf -- target/ci-logs/kv-reliability
rm -f -- target/ci-logs/kv-reliability-diagnostics.tar.gz
mkdir -p target/ci-logs/kv-reliability

finish() {
  local status=$?
  trap - EXIT
  # Upload one portable bundle instead of hundreds of files and pytest's
  # absolute "current" symlinks. Keep JUnit separately accessible in CI.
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

# shellcheck disable=SC1091
source .buildkite/scripts/install_packages.sh python-acc

# GDB needs the named function boundaries. Build the Router application with
# the existing dev profile; test execution below remains entirely in pytest.
cargo build --bin vllm-router
install -m 755 target/debug/vllm-router /tmp/venv/bin/vllm-router

# The installed executable is on the activated venv's PATH. No selection flag
# or Router-path override is needed; missing debugger prerequisites fail hard.
pytest --confcutdir=tests/python/e2e/acc tests/python/e2e/acc -v \
  --basetemp=target/ci-logs/kv-reliability/cases \
  --junitxml=target/ci-logs/kv-reliability/junit.xml
