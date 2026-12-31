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
        "--program",
        action="store_true",
        help="Run Router Program admission with KV-aware placement on AgentX",
    )
    parser.addoption(
        "--competitor",
        choices=("smg", "dynamo"),
        help="Run the selected competitor on the AgentX workloads",
    )


def _scenario_cells(
    competitor: str | None = None, *, program: bool = False
) -> list[tuple[Path, int]]:
    if program and competitor:
        raise pytest.UsageError("Choose either --program or --competitor")
    cells = []
    for path in sorted(CASES_DIR.glob("*.json")):
        raw = load_case(path)
        if program != ("program_scheduling" in raw.get("router_params", {})):
            continue
        if competitor is None and "competitors" in raw:
            continue
        if competitor is not None and competitor not in raw.get("competitors", {}):
            continue
        cells.extend((path, level) for level in concurrency_levels(raw))
    return cells


def pytest_generate_tests(metafunc):
    if {"case_file", "concurrency", "competitor"} <= set(metafunc.fixturenames):
        competitor = metafunc.config.getoption("--competitor")
        cells = _scenario_cells(
            competitor, program=metafunc.config.getoption("--program")
        )
        prefix = f"{competitor}/" if competitor else ""
        metafunc.parametrize(
            ("case_file", "concurrency", "competitor"),
            [(path, level, competitor) for path, level in cells],
            ids=[f"{prefix}{path.stem}/c{level}" for path, level in cells],
        )
