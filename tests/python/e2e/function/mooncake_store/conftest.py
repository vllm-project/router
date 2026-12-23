"""Shared fixtures; real engine imports/downloads are lazy and GPU-only."""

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


@pytest.fixture(scope="session")
def store_models():
    import json
    import os

    from huggingface_hub import snapshot_download

    from tests.python.e2e.function.mooncake_store.real_worker import REVISIONS

    # An existing manifest lets offline debug runs reuse the pinned snapshots.
    if path := os.environ.get("MOONCAKE_REAL_MODEL_MANIFEST"):
        return json.loads(Path(path).read_text())
    return {
        model: {
            "path": snapshot_download(
                model,
                revision=revision,
                allow_patterns=[
                    "*.json",
                    "*.safetensors",
                    "*.model",
                    "*.txt",
                    "*.jinja*",
                    "*.tiktoken",
                ],
                max_workers=2,
            ),
            "revision": revision,
        }
        for model, revision in REVISIONS.items()
    }


@pytest.fixture(scope="module")
def real_store_pair(request, tmp_path_factory, store_models):
    from tests.python.e2e.function.mooncake_store.real_worker import RealStorePair

    pair = RealStorePair(
        tmp_path_factory.mktemp(request.param), request.param, store_models
    )
    try:
        pair.start()
        yield pair
    finally:
        pair.close()
