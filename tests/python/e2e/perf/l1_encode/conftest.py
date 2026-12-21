"""Fixtures for the L1 prefix-encoding-cache perf suite."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

from tests.python.e2e.perf.l1_encode.check import hit_tag
from tests.python.e2e.perf.l1_encode.stack_launcher import L1Stack
from tests.python.e2e.perf.path import get_perf_results_dir

_DIR = Path(__file__).resolve().parent
BENCH_SCRIPT = _DIR.parents[4] / "benches" / "backend" / "bench_prefix_kvhit.py"


def _progress(msg: str) -> None:
    print(f"[perf] {msg}", file=sys.stderr, flush=True)


def load_bench_module():
    spec = importlib.util.spec_from_file_location("bench_prefix_kvhit_l1", BENCH_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {BENCH_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pytest_generate_tests(metafunc):
    if metafunc.definition.name != "test_l1_encode":
        return
    if "wave" not in metafunc.fixturenames:
        return
    case = getattr(metafunc.cls, "l1_case", None)
    if case is None:
        return
    ids = [
        f"hit{hit_tag(wave.hit_rate)}-c{wave.concurrency}-r{wave.requests}"
        for wave in case.waves
    ]
    metafunc.parametrize("wave", case.waves, ids=ids)


@pytest.fixture(scope="session")
def bench_mod():
    return load_bench_module()


def pytest_pycollect_makeitem(collector, name, obj):
    """Collect ``test_name`` classes from the case JSON. Pytest's default only keeps ``Test*``."""
    if not isinstance(obj, type) or getattr(obj, "l1_case", None) is None:
        return None
    return pytest.Class.from_parent(collector, name=name)


@pytest.fixture(scope="class")
def l1_case(request):
    case = request.cls.l1_case
    if not case.model:
        pytest.skip("MODEL is empty and the case has no Hugging Face model id")
    os.environ["MODEL"] = case.model
    return case


@pytest.fixture(scope="class")
def l1_output_dir(l1_case, bench_mod):
    """One directory per L1 arm and session: ``l1on_<stamp>`` or ``l1off_<stamp>``."""
    arm = "l1on" if l1_case.l1_on else "l1off"
    path = Path(
        bench_mod.default_output_dir(
            {"backend_label": arm}, results_parent=get_perf_results_dir("l1_encode")
        )
    )
    _progress(f"results directory: {path.resolve()}")
    return path


@pytest.fixture(scope="class")
def l1_stack(l1_case, l1_output_dir):  # noqa: ARG001
    stack = L1Stack(l1_case, l1_case.model)
    stack.prepare()
    try:
        stack.start()
        yield stack
    finally:
        stack.stop()
