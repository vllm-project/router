"""Native SMG and Dynamo competitors for the four-GPU policy suite."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import yaml

from tests.python.helpers.process import launch_worker, vllm_serve_cmd

if TYPE_CHECKING:
    from tests.python.e2e.perf.router_policy.stack_launcher import RouterPolicyStack


def smg_worker_command(run: RouterPolicyStack, i: int, engine: dict) -> list[str]:
    """Use SMG's vLLM gRPC servicer with the shared engine options."""
    cmd = vllm_serve_cmd(
        "vllm",
        run.case.model,
        host="127.0.0.1",
        port=run.ports["grpc"][i],
        grpc=True,
        # SMG 0.19 Rust cannot decode vLLM 0.36 EngineCoreOutputs.
        servicer_impl="python",
        served_model_name=run.case.served_model_name,
        **engine,
    )
    return [
        run.case.python,
        "-m",
        "tests.python.e2e.perf.router_policy.competitors.smg_worker",
        str(run.ports["http"][i]),
        *cmd[1:],
    ]


def smg_router_command(run: RouterPolicyStack) -> list[str]:
    ports = run.ports
    cmd = [
        run.case.python,
        "-m",
        "smg.cli",
        "launch",
        "--host",
        "127.0.0.1",
        "--port",
        str(ports["router"]),
        "--prometheus-host",
        "127.0.0.1",
        "--prometheus-port",
        str(ports["metrics"]),
        "--model-path",
        run.case.model,
        "--policy",
        "cache_aware",
        "--block-size",
        str(run.case.per_worker.get("block_size", 16)),
        "--cache-index",
        "tree",
        "--routing-key-override",
        "--assignment-mode",
        "delegate",
        "--routing-key-headers",
        "x-smg-routing-key",
        "--max-idle-secs",
        "1800",
        "--priority-scheduler-enabled",
        # Long AgentX prefills and cold NIXL handoffs can exceed SMG's 3s default.
        "--worker-wedge-secs",
        "120",
        "--worker-startup-timeout-secs",
        "180",
    ]
    urls = [f"grpc://127.0.0.1:{p}" for p in ports["grpc"]]
    n = run.case.prefill_count
    if n:
        cmd.extend(
            [
                "--pd-disaggregation",
                "--prefill-policy",
                "cache_aware",
                "--decode-policy",
                "cache_aware",
            ]
        )
        for url in urls[:n]:
            cmd.extend(["--prefill", url])
        for url in urls[n:]:
            cmd.extend(["--decode", url])
    else:
        cmd.extend(["--worker-urls", *urls])
    return cmd


def dynamo_policy(disaggregated: bool) -> dict:
    """Use the ThunderAgent classifier and selector with the live KV index."""
    # ThunderAgent's v1.6 scorer requests LOAD only. In the aggregated
    # case the default selector honors the classifier's exclusive affinity
    # target and also requests actual CACHE inputs. In PD, the native KV
    # prefill selector prices cache while ThunderAgent owns Decode placement.
    selection = {"aggregated": "default"}
    if disaggregated:
        selection = {
            "decode": "thunderagent",
            "prefill": "default",
            "instances": [{"name": "thunderagent", "type": "thunderagent"}],
        }
    return {
        "request_classifier": {"type": "thunderagent"},
        "worker_selection": selection,
        "router": {
            "use_kv_events": True,
            # Prefill routers force active-block tracking off, so Dynamo 1.6
            # rejects output-block tracking when the same config reaches P.
            "router_track_output_blocks": not disaggregated,
        },
    }


def dynamo_router_command(run: RouterPolicyStack) -> list[str]:
    """Attach Dynamo's native sidecars to the same vLLM gRPC engines."""
    case, ports = run.case, run.ports
    store = run.out.resolve() / "dynamo-discovery"
    store.mkdir()
    run.env.update(
        DYN_DISCOVERY_BACKEND="file",
        DYN_FILE_KV=str(store),
        DYN_NAMESPACE="router-policy-ci",
        DYN_REQUEST_PLANE="tcp",
        DYN_EVENT_PLANE="zmq",
        DYN_TCP_RPC_HOST="127.0.0.1",
        DYN_TCP_RESPONSE_STREAM_HOST="127.0.0.1",
        DYN_EVENT_PLANE_HOST="127.0.0.1",
        DYN_LOG="info,thunderagent=debug,dynamo_custom_policy_builtin::thunderagent=debug",
    )
    for i, grpc_port in enumerate(ports["grpc"]):
        role = "agg"
        if case.prefill_count:
            role = "prefill" if i < case.prefill_count else "decode"
        cmd = [
            case.python,
            "-m",
            "dynamo.vllm.sidecar",
            "--grpc-endpoint",
            f"127.0.0.1:{grpc_port}",
            "--disaggregation-mode",
            role,
        ]
        if role == "prefill":
            cmd.extend(["--component", "prefill"])
        log = run.out / f"sidecar{i}.log"
        Path(str(log) + ".command.json").write_text(json.dumps(cmd, indent=2))
        index = 2 * case.worker_count + 2 + i
        run.port_holders[index].close()
        run.port_holders[index] = None
        run.stack.append(
            launch_worker(
                cmd,
                label=f"sidecar{i}",
                env=run.env
                | {
                    "DYN_SYSTEM_PORT": str(ports["sidecar"][i]),
                    "CUDA_VISIBLE_DEVICES": "",
                },
                log_prefix="router_policy",
                log_path=log,
            )
        )
    policy = run.out.resolve() / "dynamo-policy.yaml"
    policy.write_text(yaml.safe_dump(dynamo_policy(bool(case.prefill_count))))
    # The frontend serves metrics on its public HTTP port; reserve the
    # separate system port too to avoid conflicts with other jobs.
    run.env["DYN_SYSTEM_PORT"] = str(ports["metrics"])
    return [
        case.python,
        "-m",
        "dynamo.frontend",
        "--http-host",
        "127.0.0.1",
        "--http-port",
        str(ports["router"]),
        *_dynamo_policy_args(policy),
    ]


def _dynamo_policy_args(policy: Path) -> list[str]:
    return [
        "--router-mode",
        "kv",
        "--router-policy-config",
        str(policy),
        "--router-session-affinity-mode",
        "soft",
        "--router-session-affinity-ttl-secs",
        "1800",
    ]


def external_router_command(run: RouterPolicyStack) -> list[str]:
    if run.case.router["competitor"] == "smg":
        return smg_router_command(run)
    return dynamo_router_command(run)


def verify_workers(run: RouterPolicyStack, *, deadline: float) -> None:
    """Verify each engine's model/context before the replay uses it."""
    expected = run.case.per_worker["max_model_len"]
    facts = []
    if run.case.router["competitor"] == "smg":
        import grpc
        from grpc_health.v1 import health_pb2, health_pb2_grpc
        from smg_grpc_proto.generated import vllm_engine_pb2, vllm_engine_pb2_grpc

        for i, port in enumerate(run.ports["grpc"]):
            with grpc.insecure_channel(
                f"127.0.0.1:{port}", options=[("grpc.max_reconnect_backoff_ms", 2000)]
            ) as channel:
                # Metrics start before vLLM finishes initializing the engine.
                ready = grpc.channel_ready_future(channel)
                health = health_pb2_grpc.HealthStub(channel)
                while time.monotonic() < deadline:
                    for worker in run.stack:
                        if worker.proc.poll() is not None:
                            raise RuntimeError(
                                f"{worker.label} exited during SMG startup"
                            )
                    try:
                        ready.result(timeout=1)
                    except grpc.FutureTimeoutError:
                        continue
                    status = health.Check(health_pb2.HealthCheckRequest(), timeout=5)
                    if status.status == health_pb2.HealthCheckResponse.SERVING:
                        break
                    time.sleep(1)
                else:
                    raise RuntimeError(f"SMG engine{i} failed readiness")
                info = vllm_engine_pb2_grpc.VllmEngineStub(channel).GetModelInfo(
                    vllm_engine_pb2.GetModelInfoRequest(), timeout=15
                )
                if (
                    info.max_context_length != expected
                    or info.model_path != run.case.model
                ):
                    raise RuntimeError(
                        f"SMG engine{i} has unexpected model or context length"
                    )
                facts.append(
                    {"model": info.model_path, "max_model_len": info.max_context_length}
                )
    else:
        for i, port in enumerate(run.ports["http"]):
            response = run.clients.get(f"http://127.0.0.1:{port}/v1/models")
            response.raise_for_status()
            models = response.json()["data"]
            info = next(
                (m for m in models if m["id"] == run.case.served_model_name), None
            )
            if not info or info.get("max_model_len") != expected:
                raise RuntimeError(
                    f"engine{i} has unexpected model or context length: {models}"
                )
            facts.append(info)
    (run.out / "engine-models.json").write_text(json.dumps(facts, indent=2))


def wait_competitor_ready(run: RouterPolicyStack) -> None:
    """Wait for all workers to be registered before taking the initial snapshot."""
    base = f"http://127.0.0.1:{run.ports['router']}"
    competitor = run.case.router["competitor"]
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        for proc in run.stack:
            if proc.proc.poll() is not None:
                raise RuntimeError(
                    f"{proc.label} exited before the competitor was ready"
                )
        try:
            if competitor == "dynamo":
                # v1.6 readiness URL lookup rejects some model names containing
                # slashes, including an offline model's absolute path. Check the
                # advertised serving model and the discovered generation endpoints.
                response = run.clients.get(f"{base}/v1/models")
                response.raise_for_status()
                models = response.json()
                response = run.clients.get(f"{base}/health?instances=true")
                response.raise_for_status()
                ready = response.json()
                if dynamo_workers_ready(run, models, ready):
                    (run.out / "competitor-ready.json").write_text(
                        json.dumps({"models": models, "health": ready}, indent=2)
                    )
                    return
            else:
                response = run.clients.get(f"{base}/workers")
                response.raise_for_status()
                ready = response.json()
                workers = ready["workers"] if isinstance(ready, dict) else ready
                if len(workers) == run.case.worker_count and all(
                    worker.get("is_healthy") for worker in workers
                ):
                    (run.out / "competitor-ready.json").write_text(
                        json.dumps(ready, indent=2)
                    )
                    return
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            pass
        time.sleep(2)
    raise RuntimeError(f"{competitor}: four workers did not register")


def dynamo_workers_ready(run: RouterPolicyStack, models: dict, health: dict) -> bool:
    case = run.case
    if not any(
        model["id"] == case.served_model_name
        and model["context_window"] == case.per_worker["max_model_len"]
        for model in models["data"]
    ):
        return False
    prefill = case.prefill_count
    expected = {"backend": case.worker_count - prefill}
    if prefill:
        expected["prefill"] = prefill
    instances = {}
    for instance in health["instances"]:
        if (
            instance["namespace"] == "router-policy-ci"
            and instance["endpoint"] == "generate"
        ):
            instances.setdefault(instance["component"], set()).add(
                instance["instance_id"]
            )
    return {role: len(ids) for role, ids in instances.items()} == expected


def validate_dynamo_policy():
    """Check both policies against the installed runtime before starting workers."""
    import sys
    import tempfile

    from dynamo.common.configuration.groups.router_args import build_router_config
    from dynamo.frontend.main import parse_args

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "policy.yaml"
        for disaggregated in (False, True):
            path.write_text(yaml.safe_dump(dynamo_policy(disaggregated)))
            sys.argv = ["dynamo.frontend", *_dynamo_policy_args(path)]
            config, _, _ = parse_args()
            build_router_config(config)
            print(f"Dynamo policy parsed, disaggregated={disaggregated}")


if __name__ == "__main__":
    validate_dynamo_policy()
