"""Fixtures for router_policy perf cells."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from tests.python.e2e.perf.router_policy.case_loader import (
    concurrency_levels,
    load_case,
)

CASES_DIR = Path(__file__).parent / "cases"


@pytest.fixture(autouse=True)
def _router_policy_cell_gap():
    """Let ZMQ/vLLM release ports before the next parametrized cell."""

    yield
    gap = float(os.environ.get("AGENTX_CELL_GAP_SEC", "5"))
    if gap > 0:
        time.sleep(gap)


def pytest_addoption(parser):
    parser.addoption(
        "--gateway",
        choices=("smg", "dynamo"),
        help="Run the selected gateway on the AgentX workloads",
    )


def _scenario_cells(gateway: str | None = None) -> list[tuple[Path, int]]:
    cells = []
    for path in sorted(CASES_DIR.glob("*.json")):
        raw = load_case(path)
        if gateway is None and "gateways" in raw:
            continue
        if gateway is not None and gateway not in raw.get("gateways", {}):
            continue
        cells.extend((path, level) for level in concurrency_levels(raw))
    return cells


def pytest_generate_tests(metafunc):
    if {"case_file", "concurrency", "gateway"} <= set(metafunc.fixturenames):
        gateway = metafunc.config.getoption("--gateway")
        cells = _scenario_cells(gateway)
        prefix = f"{gateway}/" if gateway else ""
        metafunc.parametrize(
            ("case_file", "concurrency", "gateway"),
            [(path, level, gateway) for path, level in cells],
            ids=[f"{prefix}{path.stem}/c{level}" for path, level in cells],
        )
