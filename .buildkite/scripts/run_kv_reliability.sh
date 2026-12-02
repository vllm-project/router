#!/usr/bin/env bash
# Install the job dependencies and run every Python mock reliability scenario.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Do not upload reports or logs left by an earlier attempt if setup fails.
rm -rf -- target/ci-logs/kv-reliability
mkdir -p target/ci-logs/kv-reliability
trap 'chmod -R a+rX target/ci-logs/kv-reliability' EXIT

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
