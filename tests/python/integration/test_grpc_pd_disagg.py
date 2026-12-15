"""L4 tests for Rust gRPC prefill/decode.

The ready smoke runs with one GPU per role. Nightly accuracy runs with two
data-parallel ranks per role. Buildkite selects each case by its card count.
"""

import os
import subprocess
from pathlib import Path

import pytest

from ..helpers.mark import hardware_test

pytestmark = [pytest.mark.ready]


def _run_grpc_pd_disagg(env: dict[str, str]) -> None:
    script = (
        Path(__file__).resolve().parents[1]
        / "e2e"
        / "pd_disagg_vllm"
        / "run_grpc_pd_accuracy_test.sh"
    )
    completed = subprocess.run(
        ["bash", str(script)],
        env=env,
        check=False,
    )
    assert completed.returncode == 0, completed.returncode


@hardware_test(res={"cuda": "L4"}, num_cards=2)
def test_grpc_pd_disagg_smoke():
    _run_grpc_pd_disagg(
        {
            **os.environ,
            "INTRA_NODE_DP_SIZE": "1",
            "PREFILL_GPUS": "0",
            "DECODE_GPUS": "1",
            "RUN_LM_EVAL": "0",
            "NUM_REQUESTS": "4",
            "NUM_STREAMING_REQUESTS": "1",
        }
    )


@hardware_test(res={"cuda": "L4"}, num_cards=4)
def test_grpc_pd_disagg_accuracy():
    _run_grpc_pd_disagg(os.environ.copy())
