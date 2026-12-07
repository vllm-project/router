"""Check the gRPC P/D launcher before any GPU worker is started."""

from contextlib import ExitStack
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys

import pytest


pytestmark = [pytest.mark.ready, pytest.mark.cpu]
ROOT = Path(__file__).resolve().parents[3]


def port_pair(stack):
    for _ in range(20):
        first = socket.socket()
        first.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        first.bind(("127.0.0.1", 0))
        second = socket.socket()
        second.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            second.bind(("127.0.0.1", first.getsockname()[1] + 1))
        except (OSError, OverflowError):
            first.close()
            second.close()
            continue
        stack.callback(first.close)
        stack.callback(second.close)
        return first, second
    pytest.fail("could not reserve two adjacent test ports")


def executable(path, body):
    path.write_text("#!/usr/bin/env bash\nset -eu\n" + body, encoding="utf-8")
    path.chmod(0o755)


@pytest.mark.parametrize(
    "fault",
    [
        "prefill_rank1_listener",
        "decode_rank1_listener",
        "prefill_rank1_bound",
        "decode_rank1_bound",
        "overlapping_ranges",
        "zero_port",
        "negative_port",
        "out_of_range_port",
    ],
)
def test_unavailable_port_fails_before_launch(tmp_path, fault):
    bash = os.environ.get("TEST_BASH") or shutil.which("bash")
    if not bash or sys.platform != "linux":
        pytest.skip("the GPU launcher runs under Linux bash")
    commands = tmp_path / "commands"
    commands.mkdir()
    executable(commands / "nvidia-smi", "exit 0\n")
    executable(
        commands / "python3",
        'if [ "$1" = -c ] && [ "$2" = "import nixl._api" ]; then exit 0; fi\n'
        f'exec {shlex.quote(sys.executable)} "$@"\n',
    )
    worker = commands / "vllm-rs"
    executable(
        worker,
        'if [ "$1" = --version ]; then echo "vllm-rs 0.30.0"; exit 0; fi\n'
        'echo launched >> "$WORKER_LAUNCH_TRACE"\nexit 7\n',
    )
    trace = tmp_path / "launched"
    environment = dict(os.environ)
    environment.update(
        PATH=str(commands) + os.pathsep + environment["PATH"],
        VLLM_RS=str(worker),
        ROUTER_BIN=str(worker),
        LOG_DIR=str(tmp_path / "logs"),
        WORKER_LAUNCH_TRACE=str(trace),
        INTRA_NODE_DP_SIZE="2",
        PREFILL_GPUS="0,1",
        DECODE_GPUS="2,3",
        NO_PROXY="127.0.0.1,localhost",
    )
    with ExitStack() as stack:
        prefill = port_pair(stack)
        decode = port_pair(stack)
        environment["PREFILL_SIDE_PORT"] = str(prefill[0].getsockname()[1])
        environment["DECODE_SIDE_PORT"] = str(decode[0].getsockname()[1])
        service_probes = []
        for name in (
            "PREFILL_HTTP_PORT",
            "PREFILL_GRPC_PORT",
            "DECODE_HTTP_PORT",
            "DECODE_GRPC_PORT",
            "ROUTER_PORT",
        ):
            sock = stack.enter_context(socket.socket())
            sock.bind(("127.0.0.1", 0))
            environment[name] = str(sock.getsockname()[1])
            service_probes.append(sock)
        invalid_port = {
            "zero_port": 0,
            "negative_port": -1,
            "out_of_range_port": 65536,
        }.get(fault)
        if invalid_port is not None:
            environment["ROUTER_PORT"] = str(invalid_port)
            occupied = None
            conflict = invalid_port
        elif fault == "overlapping_ranges":
            environment["DECODE_SIDE_PORT"] = environment["PREFILL_SIDE_PORT"]
            occupied = None
            conflict = prefill[0].getsockname()[1]
        else:
            occupied = (prefill if fault.startswith("prefill") else decode)[1]
            if fault.endswith("listener"):
                occupied.listen()
            conflict = occupied.getsockname()[1]
        # Release the probes, retaining only the conflicting socket while the
        # actual launcher runs. The no-listen variant also defeats TCP probes.
        for sock in (*prefill, *decode, *service_probes):
            if sock is not occupied:
                sock.close()
        result = subprocess.run(
            [
                bash,
                str(
                    ROOT
                    / "tests/python/e2e/pd_disagg_vllm/run_grpc_pd_accuracy_test.sh"
                ),
            ],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=15,
        )
    assert result.returncode != 0, result.stdout
    assert f"port {conflict}" in result.stderr, result.stderr
    if invalid_port is not None:
        assert "expected a port in 1..65535" in result.stderr, result.stderr
    assert not trace.exists(), (
        "a worker started before all configured ports were checked"
    )
