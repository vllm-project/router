"""Exercise cross-node startup, resource validation and step cleanup on CPU."""

import json
from types import SimpleNamespace

import pytest

from tests.python.e2e.function.kv_aware import slurm

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


@pytest.fixture
def cluster(monkeypatch, tmp_path):
    case = {
        "model": "test/nvfp4",
        "local_model_env": "KV_AWARE_TEST_NVFP4_MODEL",
        "worker_count": 2,
        "worker_params": {"tensor_parallel_size": 8},
        "deployments": ["1p1d_nixl"],
    }
    state = SimpleNamespace(
        nodes=["node-a", "node-b"],
        steps=[],
        events=[],
        bad=None,
        allocation_gpus=8,
        listener_owned=True,
        vllm_version="0.36.0",
    )
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node-[a,b]")
    monkeypatch.setenv("KV_AWARE_SLURM_IMAGE", "/shared/ci.sqsh")
    monkeypatch.setenv("KV_AWARE_SLURM_MOUNTS", "/shared:/shared")
    monkeypatch.setenv("KV_AWARE_SLURM_PYTHON", "/venv/bin/python")

    class Step:
        def __init__(self, command, **kwargs):
            self.command = command
            self.role = command[command.index("--role") + 1]
            self.returncode = 7 if state.bad == self.role else None
            state.events.append(("start", self.role))
            state.steps.append(self)
            if self.returncode is None:
                node = next(
                    arg.split("=", 1)[1]
                    for arg in command
                    if arg.startswith("--nodelist=")
                )
                ready = {
                    "node": node,
                    "role": self.role,
                    "protocol": "http",
                    "gpu_count": state.allocation_gpus,
                    "listener_owned": state.listener_owned,
                    "vllm_version": state.vllm_version,
                }
                (tmp_path / f"{self.role}-ready.json").write_text(json.dumps(ready))

        def poll(self):
            state.events.append(("poll", self.role))
            return self.returncode

        def terminate(self):
            state.events.append(("stop", self.role))
            self.returncode = -15

        def wait(self, timeout):
            return self.returncode

    monkeypatch.setattr(
        slurm,
        "subprocess",
        SimpleNamespace(
            check_output=lambda *a, **kw: "\n".join(state.nodes),
            Popen=Step,
            TimeoutExpired=TimeoutError,
            STDOUT=-2,
        ),
    )
    return state, case, tmp_path


def test_two_eight_gpu_steps_launch_concurrently_and_stop(cluster):
    state, case, directory = cluster
    with slurm.slurm_workers(case, "http", directory) as workers:
        assert [w["node"] for w in workers] == ["node-a", "node-b"]
        assert state.events[:2] == [("start", "prefill"), ("start", "decode")]
        for step in state.steps:
            assert "--gres=gpu:8" in step.command
            assert "/venv/bin/python" in step.command
            assert "tests.python.e2e.function.kv_aware.slurm" in step.command
            assert not step.returncode
    assert [e for e in state.events if e[0] == "stop"] == [
        ("stop", "decode"),
        ("stop", "prefill"),
    ]


def test_failed_peer_stops_surviving_worker(cluster):
    state, case, directory = cluster
    state.bad = "decode"
    with pytest.raises(RuntimeError, match="decode step exited with 7"):
        with slurm.slurm_workers(case, "http", directory):
            pytest.fail("A failed peer must not yield a usable stack")
    assert ("stop", "prefill") in state.events


@pytest.mark.parametrize("nodes", [["node-a"], ["node-a", "node-a"], ["a", "b", "c"]])
def test_wrong_node_allocation_fails_before_launch(cluster, nodes):
    state, case, directory = cluster
    state.nodes = nodes
    with pytest.raises(RuntimeError, match="exactly two distinct nodes"):
        with slurm.slurm_workers(case, "http", directory):
            pytest.fail("Invalid allocation must fail")
    assert not state.steps


@pytest.mark.parametrize("bad_readiness", ["gpu_count", "listener", "version"])
def test_invalid_worker_readiness_fails_and_cleans_up(cluster, bad_readiness):
    state, case, directory = cluster
    if bad_readiness == "gpu_count":
        state.allocation_gpus = 4
    elif bad_readiness == "version":
        state.vllm_version = "0.30.0"
    else:
        state.listener_owned = False
    with pytest.raises(RuntimeError, match="allocation|readiness"):
        with slurm.slurm_workers(case, "http", directory):
            pytest.fail("Invalid readiness must fail")
    assert len([e for e in state.events if e[0] == "stop"]) == 2


def test_cross_node_launch_requires_explicit_allocation(cluster, monkeypatch):
    state, case, directory = cluster
    monkeypatch.delenv("SLURM_JOB_NODELIST")
    with pytest.raises(RuntimeError, match="requires SLURM_JOB_NODELIST"):
        with slurm.slurm_workers(case, "http", directory):
            pytest.fail("Missing allocation must fail")
    assert not state.steps
