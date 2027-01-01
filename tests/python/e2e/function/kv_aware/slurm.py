"""Launch the canonical 1P1D pytest fixture on two Slurm/Pyxis nodes.

Each worker verifies its own listener locally before publishing readiness.
The controller runs the normal hybrid test; it does not replace its assertions.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import time
from contextlib import ExitStack, contextmanager
from importlib.metadata import version
from math import ceil
from pathlib import Path
from uuid import uuid4

from tests.python.e2e.function.helpers import launch

VLLM_VERSION = "0.36.0"


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Cross-node launch requires {name}; see kv_aware/README.md")
    return value


def _stop_step(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


@contextmanager
def slurm_workers(case: dict, protocol: str, directory: Path):
    """Own both remote steps for the entire lifetime of one canonical test."""
    if case["worker_count"] != 2 or "1p1d_nixl" not in case["deployments"]:
        raise ValueError("Cross-node launch requires a two-worker 1P1D case")
    allocation = _required_env("SLURM_JOB_NODELIST")
    image = _required_env("KV_AWARE_SLURM_IMAGE")
    mounts = _required_env("KV_AWARE_SLURM_MOUNTS")
    nodes = subprocess.check_output(
        ["scontrol", "show", "hostnames", allocation], text=True
    ).split()
    if len(nodes) != 2 or len(set(nodes)) != 2:
        raise RuntimeError(
            f"Cross-node 1P1D requires exactly two distinct nodes: {nodes}"
        )
    tp = case["worker_params"].get("tensor_parallel_size", 1)
    source = Path(__file__).resolve().parents[5]
    directory = directory.resolve()
    case_file = directory / "slurm-case.json"
    case_file.write_text(json.dumps(case), encoding="utf-8")
    model_path = os.environ.get(case["local_model_env"]) or case["model"]
    startup_timeout = case.get("worker_health_timeout_sec", 600)
    # Container creation has its own budget; model startup keeps the case budget.
    deadline = time.monotonic() + 420 + startup_timeout
    with ExitStack() as cleanup:
        steps = []
        for node, role in zip(nodes, ("prefill", "decode")):
            output = cleanup.enter_context(
                (directory / f"{role}-srun.log").open("w", encoding="utf-8")
            )
            command = [
                "srun",
                "--exact",
                "--nodes=1",
                "--ntasks=1",
                f"--nodelist={node}",
                f"--gres=gpu:{tp}",
                "--cpus-per-task=48",
                "--mem=700G",
                "--kill-on-bad-exit=1",
                f"--container-image={image}",
                f"--container-mounts={mounts}",
                f"--container-workdir={source}",
                "--no-container-mount-home",
                "--no-container-entrypoint",
                "--container-writable",
                "--container-remap-root",
                os.environ.get("KV_AWARE_SLURM_PYTHON", "python"),
                "-m",
                "tests.python.e2e.function.kv_aware.slurm",
                "--case",
                str(case_file),
                "--directory",
                str(directory),
                "--protocol",
                protocol,
                "--role",
                role,
                "--model",
                model_path,
            ]
            proc = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
            cleanup.callback(_stop_step, proc)
            steps.append((role, node, proc))
        workers = []
        for role, node, _ in steps:
            ready = directory / f"{role}-ready.json"
            while not ready.exists():
                for step_role, _, step in steps:
                    if step.poll() is not None:
                        raise RuntimeError(
                            f"{step_role} step exited with {step.returncode}; "
                            f"see {directory / (step_role + '-srun.log')}"
                        )
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{role} startup timed out; see {directory}")
                time.sleep(1)
            worker = json.loads(ready.read_text(encoding="utf-8"))
            if worker["node"] != node or worker["gpu_count"] != tp:
                raise RuntimeError(f"Unexpected allocation for {role}: {worker}")
            if worker["role"] != role or worker["protocol"] != protocol:
                raise RuntimeError(f"Unexpected endpoint for {role}: {worker}")
            if not worker["listener_owned"] or worker["vllm_version"] != VLLM_VERSION:
                raise RuntimeError(f"Invalid worker readiness: {worker}")
            workers.append(worker)
        # Detect a worker that died while its peer loaded.
        if any(step.poll() is not None for _, _, step in steps):
            raise RuntimeError(f"Worker exited during peer startup; see {directory}")
        yield workers


def worker_main(args):
    import shutil

    import torch

    case = json.loads(args.case.read_text(encoding="utf-8"))
    params = case["worker_params"].copy()
    tp = params.get("tensor_parallel_size", 1)
    if torch.cuda.device_count() != tp:
        raise RuntimeError(
            f"Worker requires {tp} GPUs; visible={torch.cuda.device_count()}"
        )
    worker_version = version("vllm")
    if worker_version != VLLM_VERSION:
        raise RuntimeError(
            f"Hybrid acceptance requires vLLM {VLLM_VERSION}, found {worker_version}"
        )
    (rank,) = case["router_params"]["--kv-hybrid-layout"]["ranks"]
    host = os.environ.get("SLURMD_NODENAME") or socket.gethostname()
    ip = socket.gethostbyname(host)
    if ip.startswith("127."):
        raise RuntimeError(
            f"Worker node must resolve to a routable address: {host}={ip}"
        )
    frontend = ["--served-model-name", case["model"]]
    if params.pop("language_model_only", False):
        frontend.append("--language-model-only")
    engine = []
    for name, value in params.items():
        flag = name.replace("_", "-")
        if isinstance(value, bool):
            engine.append(f"--{flag}" if value else f"--no-{flag}")
        else:
            engine.extend(
                [
                    f"--{flag}",
                    json.dumps(value) if isinstance(value, dict) else str(value),
                ]
            )
    transfer = {
        "kv_connector": "NixlConnector",
        "kv_role": "kv_producer" if args.role == "prefill" else "kv_consumer",
        "kv_load_failure_policy": "fail",
    }
    engine.extend(["--kv-transfer-config", json.dumps(transfer)])
    timeout = case.get("worker_health_timeout_sec", 600)
    log_path = args.directory / f"{args.role}.log"
    proc = None

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        with launch.reserve_available_ports(5) as ports, log_path.open(
            "w", encoding="utf-8"
        ) as output:
            http, grpc, live, replay, side = ports
            topic = uuid4().hex
            env = {
                **case.get("worker_env", {}),
                "VLLM_HOST_IP": ip,
                "VLLM_NIXL_SIDE_CHANNEL_HOST": ip,
                "VLLM_NIXL_SIDE_CHANNEL_PORT": str(side),
            }
            if any(group["kind"] == "mamba" for group in rank["groups"]):
                env["VLLM_SSM_CONV_STATE_LAYOUT"] = "DS"
            if args.role == "prefill":
                engine.extend(
                    launch.kv_events_config_argv(
                        zmq_port=live, replay_port=replay, replay_host=ip, topic=topic
                    )
                )
            http_url = f"http://{ip}:{http}"
            if args.protocol == "http":
                executable = shutil.which("vllm")
                if executable is None:
                    raise RuntimeError("vllm serve must be on the container PATH")
                proc = launch.popen_launch_vllm_http_worker(
                    executable,
                    args.model,
                    http_url,
                    gpu_id=list(range(tp)),
                    hash_seed=rank["hash_seed"],
                    extra_argv=[*frontend, "--enable-prompt-tokens-details", *engine],
                    extra_env=env,
                    log_file=output,
                )
                url = http_url
            else:
                proc = launch.popen_launch_vllm_rs_grpc_worker(
                    args.model,
                    host=ip,
                    http_port=http,
                    grpc_port=grpc,
                    base_gpu_id=list(range(tp)),
                    hash_seed=rank["hash_seed"],
                    extra_argv=[
                        *frontend,
                        "--engine-ready-timeout-secs",
                        str(ceil(timeout)),
                        "--",
                        *engine,
                    ],
                    extra_env=env,
                    log_file=output,
                )
                url = f"grpc://{ip}:{grpc}"
            launch.wait_worker_health(http_url, timeout=timeout, proc=proc)
            ready = {
                "role": args.role,
                "protocol": args.protocol,
                "node": host,
                "gpu_count": tp,
                "pid": proc.pid,
                "listener_owned": True,
                "vllm_version": worker_version,
                "url": url,
                "http_url": http_url,
                "live": f"tcp://{ip}:{live}",
                "replay": f"tcp://{ip}:{replay}",
                "topic": topic,
                "log_path": str(log_path),
            }
            temporary = args.directory / f"{args.role}-ready.tmp"
            temporary.write_text(json.dumps(ready, indent=2), encoding="utf-8")
            temporary.replace(args.directory / f"{args.role}-ready.json")
            raise SystemExit(proc.wait())
    finally:
        if proc is not None and proc.poll() is None:
            launch.terminate_process(proc, timeout=20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--protocol", choices=("http", "grpc"), required=True)
    parser.add_argument("--role", choices=("prefill", "decode"), required=True)
    parser.add_argument("--model", required=True)
    worker_main(parser.parse_args())
