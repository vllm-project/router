"""Isolated CPU scenarios using the real Router and mock workers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def acc_case(tmp_path, request):
    from tests.python.e2e.helpers.kv_runtime import Scenario

    strict = getattr(request, "param", False)
    scenario = Scenario(tmp_path, strict=strict).start()
    print(f"[reliability] scenario artifacts: {tmp_path}", flush=True)
    try:
        yield scenario
    finally:
        scenario.close()
