"""CPU mock functional cases, isolated from GPU and Python extension fixtures."""

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def store_case(tmp_path):
    from tests.python.e2e.function.mooncake_store.runtime import StoreCase

    cases = []

    def start(**options):
        case = StoreCase(tmp_path / str(len(cases)), **options)
        cases.append(case)
        case.start()
        return case

    try:
        yield start
    finally:
        for case in reversed(cases):
            case.close()
