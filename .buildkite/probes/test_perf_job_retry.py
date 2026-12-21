"""Temporary ready-lane probe: one retained pass and one persistent regression."""

import os
import json
from pathlib import Path

import pytest

from tests.python.e2e.perf.baseline import BaselineAttempt, MetricBaseline

pytestmark = [pytest.mark.ready, pytest.mark.cpu]
RESULT = Path("tests/python/e2e/results/perf/grpc/retry-probe/passed.json")


def test_already_passed():
    # If resume mistakenly reruns this scenario, fail instead of hiding it.
    assert int(os.environ.get("BUILDKITE_RETRY_COUNT", "0")) == 0
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(
        json.dumps(
            {
                "attempt": 0,
                "build_id": os.environ["BUILDKITE_BUILD_ID"],
                "job_id": os.environ["BUILDKITE_JOB_ID"],
            }
        ),
        encoding="utf-8",
    )
    print("[perf-retry-probe] Passed scenario executed on the initial attempt.")


def test_persistent_performance_regression():
    saved = json.loads(RESULT.read_text(encoding="utf-8"))
    assert saved["attempt"] == 0
    assert saved["build_id"] == os.environ["BUILDKITE_BUILD_ID"]
    if int(os.environ.get("BUILDKITE_RETRY_COUNT", "0")):
        assert saved["job_id"] != os.environ["BUILDKITE_JOB_ID"]
        print("[perf-retry-probe] Restored passing JSON from the original job.")
    print(
        "[perf-retry-probe] Expected performance failure: "
        f"job={os.environ.get('BUILDKITE_JOB_ID')} "
        f"retry={os.environ.get('BUILDKITE_RETRY_COUNT', '0')}"
    )
    attempt = BaselineAttempt(
        1, 1, (MetricBaseline("probe_latency_ms", 100, "lower", 0),)
    )
    # A completed synthetic measurement always exceeds the same strict target.
    # Use the production baseline error, so both attempts exit 42, not 1.
    attempt.check({"probe_latency_ms": 110})
