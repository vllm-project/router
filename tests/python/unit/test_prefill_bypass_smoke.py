"""Check that historical KV replay cannot release the warm smoke probe."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ..e2e.pd_disagg_vllm import prefill_bypass as smoke

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


def test_cold_and_warm_requests_wait_for_distinct_kv_events(monkeypatch):
    snapshots = iter(
        [
            smoke.Snapshot(0, 0, 0, 0, 0),
            smoke.Snapshot(0, 0, 0, 3, 0),  # Old sanity events arrive.
            smoke.Snapshot(0, 0, 0, 3, 1),  # Initial replay completes.
            smoke.Snapshot(1, 1, 0, 3, 1),  # Cold response precedes its KV event.
            smoke.Snapshot(1, 1, 0, 3, 2),  # Replay alone cannot release warm.
            smoke.Snapshot(1, 1, 0, 4, 2),
            smoke.Snapshot(1, 2, 1, 4, 2),
        ]
    )
    observed = []

    def snapshot(router):
        current = next(snapshots)
        observed.append(current)
        return current

    sent = []

    def post(url, *, json, timeout):
        sent.append((json["prompt"], observed[-1].stored, observed[-1].replayed))
        response = Mock()
        response.json.return_value = {"choices": [{}]}
        return response

    monkeypatch.setattr(smoke, "snapshot", snapshot)
    monkeypatch.setattr(smoke.requests, "post", post)
    smoke.check_pair(
        SimpleNamespace(url="http://localhost"),
        "model",
        "/v1/completions",
        {"prompt": "cold"},
        {"prompt": "warm"},
    )
    assert sent == [("cold", 3, 1), ("warm", 4, 2)]
