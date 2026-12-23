"""Standalone collection; heavy GPU imports happen only during fixture setup."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="module")
def real_store_pair(request, tmp_path_factory):
    from tests.python.e2e.function.mooncake_store_real.runtime import RealStorePair

    pair = RealStorePair(tmp_path_factory.mktemp(request.param), request.param)
    try:
        pair.start()
        yield pair
    finally:
        pair.close()
