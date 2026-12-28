"""Launch workers, the router, and replay for one router_policy cell.

Flow:
  1. Prepare the local model snapshot.
  2. Start vLLM workers (engines).
  3. Check worker readiness and start Router or the selected competitor.
  4. Run AgentInfer replay.

Merged Router cases use TraceLab. Disaggregated Router cases and both
Program and competitor workloads replay 16 AgentX sessions in two eight-session waves.
Replay executes the selected plan and writes
``result/requests.jsonl`` (per-request TTFT/latency — analysis output, not the bench input).

Configuration: load the scenario in AGENTX_CASE_FILE through case_loader.load_case
to include any workload shared with a sibling case.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import time
from dataclasses import dataclass, field, replace
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import yaml

from tests.python.e2e.perf.baseline import BaselineAttempt
from tests.python.e2e.perf.router_policy.case_loader import (
    RouterPolicyCase,
    cell_run_suffix,
    prepare_model,
)
from tests.python.e2e.perf.binaries import preflight_router_bin
from tests.python.e2e.perf.router_policy.log_summary import (
    ReplayValidator,
    print_failure_diagnostics,
    write_calibration,
)
from tests.python.helpers.ports import reserve_available_ports
from tests.python.helpers.process import (
    WorkerStartupError,
    is_address_in_use,
    RunningProc,
    launch_process,
    launch_router,
    launch_worker,
    wait_workers_ready,
    graceful_stop,
    release_all_port_holders,
    release_router_port_holders,
    release_worker_port_holders,
    reserve_port,
    router_cmd,
    vllm_rs_serve_cmd,
)


@dataclass
class RouterPolicyStack:
    """One in-flight cell. Case config stays on ``case``; processes stay here."""

    case: RouterPolicyCase
    out: Path
    env: dict[
        str, str
    ]  # Per-case overrides; helpers/process.py inherits the parent env.
    gpus: list[str]
    clients: httpx.Client
    ports: dict[str, Any] = field(default_factory=dict)
    stack: list[RunningProc] = field(default_factory=list)
    replay_proc: subprocess.Popen[Any] | None = None
    replay_stream: RunningProc | None = None
    port_holders: list[socket.socket | None] = field(default_factory=list)
    kv_port_holders: list[socket.socket | None] = field(default_factory=list)
    handshake_port_holders: list[socket.socket | None] = field(default_factory=list)
    nixl_port_holders: list[socket.socket | None] = field(default_factory=list)
    port_leases: ExitStack = field(default_factory=ExitStack)
    did_cleanup: bool = False


# Set only so SIGINT/SIGTERM can stop the cell that is running.
_active: RouterPolicyStack | None = None


def open_cell(case: RouterPolicyCase, *, out_dir: Path | None) -> RouterPolicyStack:
    """Build the run directory and process env for one case."""

    if out_dir is not None:
        out = out_dir
    else:
        suffix = cell_run_suffix()
        out = case.perf_work_root / f"{case.id}-{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    print(
        "STREAM_LOGS worker+router+replay -> stderr (pytest -sv)",
        flush=True,
    )

    py = case.python
    py_prefix = str(Path(py).parent) if ("/" in py or "\\" in py) else ""
    env: dict[str, str] = {
        "VLLM_ROUTER_MODEL": case.model,
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "8"),
        "TOKENIZERS_PARALLELISM": "false",
        "VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES": "0",
        "RUST_LOG": os.environ.get("RUST_LOG", "info"),
        "AGENTX_TASK_STAGGER": str(case.task_stagger),
        "AGENTX_TASK_WAVES": str(int(case.task_waves)),
    }
    if py_prefix:
        env["PATH"] = os.pathsep.join(
            p for p in (py_prefix, os.environ.get("PATH", "")) if p
        )
    if case.agent_infer is not None:
        existing = os.environ.get("PYTHONPATH", "").strip()
        env["PYTHONPATH"] = (
            str(case.agent_infer)
            if not existing
            else f"{case.agent_infer}{os.pathsep}{existing}"
        )
    if case.openssl_lib_dir:
        env["LD_LIBRARY_PATH"] = (
            case.openssl_lib_dir + ":" + os.environ.get("LD_LIBRARY_PATH", "")
        )
    gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if gpus == [""]:
        gpus = [str(i) for i in range(case.worker_count)]
    if len(gpus) < case.worker_count:
        raise RuntimeError(f"need {case.worker_count} GPUs, got {gpus!r}")
    return RouterPolicyStack(
        case=case,
        out=out,
        env=env,
        gpus=gpus,
        clients=httpx.Client(timeout=15),
    )


def _start_replay(
    run: RouterPolicyStack, command: list[str], log: Path
) -> subprocess.Popen[Any]:
    """Agentinfer replay. Its own session so a stall can stop the whole group.

    Stdout is copied to ``replay.log`` and also printed on stderr.
    """

    Path(str(log) + ".command.json").write_text(
        json.dumps(command, indent=2), encoding="utf-8"
    )
    running = launch_process(
        command,
        label="replay",
        log_path=log,
        log_prefix="router_policy",
        env=run.env,
        start_new_session=True,
    )
    run.replay_proc = running.proc
    run.replay_stream = running
    return running.proc


def cleanup(run: RouterPolicyStack) -> None:
    if run.did_cleanup:
        return
    run.did_cleanup = True
    if run.replay_proc is not None:
        graceful_stop(run.replay_proc, 45.0, process_group=True, kill_grace=15)
        run.replay_proc = None
    if run.replay_stream is not None:
        run.replay_stream.stop()
        run.replay_stream = None
    for proc in reversed(run.stack):
        proc.stop()
    run.stack.clear()
    release_all_port_holders(run.port_holders)
    release_all_port_holders(run.kv_port_holders)
    release_all_port_holders(run.handshake_port_holders)
    release_all_port_holders(run.nixl_port_holders)
    run.port_leases.close()


def interrupted(*_):
    if _active is not None:
        cleanup(_active)
    raise SystemExit(130)


def _release_kv_port_holders(run: RouterPolicyStack, worker: int) -> None:
    """Close this worker's PUB and replay holders so the engine can bind them."""

    holders = run.kv_port_holders
    for index in (worker * 2, worker * 2 + 1):
        if index >= len(holders) or holders[index] is None:
            continue
        try:
            holders[index].close()
        except OSError:
            pass
        holders[index] = None


def allocate_ports(run: RouterPolicyStack, *, exclude: set[int] | None = None) -> None:
    """Lease non-ephemeral ports through teardown; hold sockets until launch."""
    for holders in (
        run.port_holders,
        run.kv_port_holders,
        run.handshake_port_holders,
        run.nixl_port_holders,
    ):
        release_all_port_holders(holders)
    run.port_leases.close()
    n = run.case.worker_count
    holders, kv_holders, handshake_holders, nixl_holders = [], [], [], []
    count = 5 * n + 2 + (n if run.case.prefill_count else 0)
    competitor = getattr(run.case, "router", {}).get("competitor")
    excluded = exclude or set()
    if competitor == "dynamo":
        # Dynamo parses the frontend and sidecar system ports as signed i16.
        count += n
        excluded = excluded.union(range(32768, 65536))
    with ExitStack() as reservations:
        leased = iter(
            reservations.enter_context(reserve_available_ports(count, exclude=excluded))
        )

        def reserve(target) -> int:
            port = reserve_port(target, port=next(leased))
            reservations.callback(target[-1].close)
            return port

        alloc: dict[str, Any] = {
            name: [reserve(holders) for _ in range(n)] for name in ("http", "grpc")
        }
        alloc["router"] = reserve(holders)
        alloc["metrics"] = reserve(holders)
        if run.case.prefill_count:
            alloc["nixl_side"] = [reserve(nixl_holders) for _ in range(n)]
        alloc["kv_pub"], alloc["kv_replay"] = [], []
        for _ in range(n):
            alloc["kv_pub"].append(reserve(kv_holders))
            alloc["kv_replay"].append(reserve(kv_holders))
        alloc["handshake"] = [reserve(handshake_holders) for _ in range(n)]
        if competitor == "dynamo":
            alloc["sidecar"] = [reserve(holders) for _ in range(n)]
            alloc["router_metrics"] = alloc["router"]
        run.port_leases.enter_context(reservations.pop_all())
    run.port_holders = holders
    run.kv_port_holders = kv_holders
    run.handshake_port_holders = handshake_holders
    run.nixl_port_holders = nixl_holders
    run.ports.clear()
    run.ports.update(alloc)


def engine_command(run: RouterPolicyStack, i: int):
    pw = run.case.per_worker
    ports = run.ports
    cpu_bytes = int(pw.get("cpu_kv_bytes", 0))
    # GiB for --kv-offloading-size. cpu_kv_bytes == 0 leaves host offload off.
    engine: dict[str, Any] = {
        "tensor_parallel_size": pw.get("tensor_parallel_size", 1),
        "block_size": pw.get("block_size"),
        "max_model_len": pw.get("max_model_len", 262144),
        "max_num_seqs": pw.get("max_num_seqs", 16),
        "max_num_batched_tokens": pw.get("max_num_batched_tokens", 32768),
        "enable_prefix_caching": True,
        "prefix_caching_hash_algo": pw.get("prefix_caching_hash_algo", "sha256_cbor"),
        "dtype": pw.get("dtype", "bfloat16"),
        "gpu_memory_utilization": pw.get("gpu_memory_utilization"),
        "kv_cache_metrics": bool(pw.get("kv_cache_metrics")),
        "kv_cache_metrics_sample": pw.get("kv_cache_metrics_sample"),
        "kv_cache_memory_bytes": pw.get("kv_cache_memory_bytes", 107374182400),
    }
    if cpu_bytes > 0:
        engine["kv_offloading_backend"] = "native"
        engine["kv_offloading_size"] = f"{cpu_bytes / (1024**3):g}"
        engine["kv_transfer_config"] = {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "spec_name": "CPUOffloadingSpec",
                "cpu_bytes_to_use": cpu_bytes,
                "blocks_per_chunk": 16,
                "self_describing_kv_events": True,
            },
        }
    if run.case.prefill_count:
        engine["kv_transfer_config"] = {
            "kv_connector": "NixlConnector",
            "kv_role": "kv_producer" if i < run.case.prefill_count else "kv_consumer",
        }
        engine["disable_hybrid_kv_cache_manager"] = True
    engine["safetensors_load_strategy"] = "prefetch"
    # vLLM 0.30 binds PUB only for wildcard addresses; Router's static
    # subscriber supports the inverse connection direction, while SMG and
    # Dynamo native relays connect to the publisher.
    publisher_host = (
        "*" if run.case.router.get("competitor") in ("smg", "dynamo") else "127.0.0.1"
    )
    engine["kv_events_config"] = {
        "enable_kv_cache_events": True,
        "publisher": "zmq",
        "endpoint": f"tcp://{publisher_host}:{ports['kv_pub'][i]}",
        "replay_endpoint": f"tcp://127.0.0.1:{ports['kv_replay'][i]}",
        "buffer_steps": 10000,
        # vLLM 0.30 has no instance_topic option; use a fresh topic per start.
        "topic": uuid4().hex,
    }
    if pw.get("enforce_eager"):
        engine["enforce_eager"] = True
    if run.case.router.get("competitor") == "smg":
        from tests.python.e2e.perf.router_policy.competitors.launch import (
            smg_worker_command,
        )

        return smg_worker_command(run, i, engine)
    return vllm_rs_serve_cmd(
        run.case.vllm_rs,
        run.case.model,
        host="127.0.0.1",
        port=ports["http"][i],
        grpc_port=ports["grpc"][i],
        handshake_port=ports["handshake"][i],
        language_model_only=True,
        enable_prompt_tokens_details=True,
        reasoning_parser="none",
        tool_call_parser="none",
        served_model_name=run.case.served_model_name,
        engine_flags=engine,
    )


def start_workers(run: RouterPolicyStack, *, timeout: float = 1800) -> None:
    """Retry early bind exits at most twice, within the original group deadline."""
    deadline = time.monotonic() + timeout
    excluded: set[int] = set()
    try:
        for attempt in range(3):
            (run.out / "ports.json").write_text(
                json.dumps(run.ports, indent=2), encoding="utf-8"
            )
            try:
                _start_workers_once(run, deadline=deadline)
                return
            except WorkerStartupError as error:
                failed = next(
                    (worker for worker in run.stack if worker.proc is error.process),
                    None,
                )
                output = error.output
                if failed is not None:
                    failed.stop()
                    with failed.lock:
                        output += "".join(failed.lines)
                if (
                    not error.before_ready
                    or error.process.returncode == 0
                    or not is_address_in_use(output)
                    or attempt == 2
                    or time.monotonic() >= deadline
                ):
                    raise
                print(f"WORKER_PORT_RETRY {attempt + 1}/2: {error}", flush=True)
                excluded.update(
                    port
                    for value in run.ports.values()
                    for port in (value if isinstance(value, list) else [value])
                )
                cleanup(run)
                if time.monotonic() >= deadline:
                    raise
                (run.out / "ports.json").replace(
                    run.out / f"ports.json.attempt-{attempt + 1}"
                )
                for path in run.out.glob("engine*.log*"):
                    if path.name.endswith((".log", ".command.json")):
                        path.replace(
                            path.with_name(f"{path.name}.attempt-{attempt + 1}")
                        )
                run.did_cleanup = False
                allocate_ports(run, exclude=excluded)
    except BaseException:
        cleanup(run)
        raise


def _start_workers_once(run: RouterPolicyStack, *, deadline: float) -> None:
    case, ports = run.case, run.ports
    workers = []
    competitor = getattr(case, "router", {}).get("competitor")
    for i in range(case.worker_count):
        release_worker_port_holders(run.port_holders, i, case.worker_count)
        _release_kv_port_holders(run, i)
        worker_env = run.env | {"CUDA_VISIBLE_DEVICES": run.gpus[i]}
        if case.prefill_count:
            run.nixl_port_holders[i].close()
            run.nixl_port_holders[i] = None
            worker_env.update(
                VLLM_NIXL_SIDE_CHANNEL_HOST="127.0.0.1",
                VLLM_NIXL_SIDE_CHANNEL_PORT=str(ports["nixl_side"][i]),
                UCX_TLS=os.environ.get("UCX_TLS", "all"),
            )
        if competitor == "smg":
            worker_env.update(
                SMG_VLLM_SERVICER_IMPL="rust",
                SMG_VLLM_SERVICER_WARMUP="off",
            )
        elif competitor == "dynamo":
            # Dynamo 1.6 accepts numeric external block hashes. This
            # vLLM flag changes the event wire encoding, not cache hashing.
            worker_env["VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES"] = "1"
        worker_cmd = engine_command(run, i)
        worker_log = run.out / f"engine{i}.log"
        Path(str(worker_log) + ".command.json").write_text(
            json.dumps(worker_cmd, indent=2), encoding="utf-8"
        )
        run.handshake_port_holders[i].close()
        run.handshake_port_holders[i] = None
        worker = launch_worker(
            worker_cmd,
            label=f"engine{i}",
            env=worker_env,
            log_prefix="router_policy",
            log_path=worker_log,
        )
        run.stack.append(worker)
        workers.append(worker)
    wait_workers_ready(
        [
            (
                f"http://127.0.0.1:{ports['http'][i]}/"
                + ("metrics" if competitor == "smg" else "health"),
                worker.proc,
                worker.label,
            )
            for i, worker in enumerate(workers)
        ],
        max(0, deadline - time.monotonic()),
        prefix="router_policy",
        verify_ownership=True,
    )
    if competitor:
        from tests.python.e2e.perf.router_policy.competitors.launch import (
            verify_workers,
        )

        verify_workers(run, deadline=deadline)


def router_command(run: RouterPolicyStack):
    rp = run.case.router
    ports = run.ports
    policy = str(rp.get("policy", run.case.policy))
    # Keep distinct result series for variants of the same Router policy.
    router_policy = (
        "kv_aware" if policy in {"kv_aware_aff", "kv_aware_bypass"} else policy
    )
    scheme = str(rp.get("protocol", "grpc"))
    url_key = "grpc" if scheme == "grpc" else "http"
    ttl = rp.get("kv_aware_session_affinity_ttl_secs")
    urls = [f"{scheme}://127.0.0.1:{port}" for port in ports[url_key]]
    program = rp.get("program_scheduling")
    if program is not None:
        router_policy = "kv_aware"
        program = {
            **program,
            "metrics_base_urls": {
                url: f"http://127.0.0.1:{port}"
                for url, port in zip(urls, ports["http"], strict=True)
            },
        }
    prefill_count = run.case.prefill_count
    cmd = router_cmd(
        run.case.router_bin,
        host="127.0.0.1",
        port=ports["router"],
        worker_urls=urls if not prefill_count else None,
        vllm_pd_disaggregation=bool(prefill_count),
        kv_connector="nixl" if prefill_count else None,
        worker_startup_timeout_secs=int(rp.get("worker_startup_timeout_secs", 60)),
        prometheus_host="127.0.0.1",
        prometheus_port=ports["metrics"],
        policy=router_policy,
        enable_program_scheduling=program is not None,
        program_scheduling_config_json=program,
        pd_bypass_policy=rp.get("pd_bypass_policy"),
        pd_bypass_d_max_tokens=rp.get("pd_bypass_d_max_tokens"),
        worker_startup_check_interval=1,
        router_temperature=rp.get("router_temperature", 0),
        kv_penalty_host=rp.get("kv_penalty_host", 0.8),
        kv_penalty_external=rp.get("kv_penalty_external", 0.6),
        kv_penalty_disk=rp.get("kv_penalty_disk", 0.3),
        cache_threshold=rp.get("cache_threshold", 0.3),
        balance_abs_threshold=rp.get("balance_abs_threshold", 64),
        balance_rel_threshold=rp.get("balance_rel_threshold", 1.5),
        max_tree_size=rp.get("max_tree_size") or None,
        kv_aware_session_affinity_ttl_secs=(
            ttl if ttl and policy == "kv_aware_aff" else None
        ),
    )

    if prefill_count:
        for url in urls[:prefill_count]:
            cmd.extend(["--prefill", url])
        for url in urls[prefill_count:]:
            cmd.extend(["--decode", url])
    return cmd


def metrics_port(run: RouterPolicyStack) -> int:
    return run.ports.get("router_metrics", run.ports["metrics"])


def runtime_config(run: RouterPolicyStack):
    case = run.case
    ports = run.ports
    values = yaml.safe_load(case.replay_config.read_text(encoding="utf-8"))
    served = case.served_model_name
    values["experiment"].update(
        task_num=case.task_num,
        max_concurrency=case.concurrency,
        task_timeout_seconds=7200,
        run_timeout_seconds=86400,
    )
    values["backend"].update(
        base_url=f"http://127.0.0.1:{ports['router']}",
        metrics_url=f"http://127.0.0.1:{metrics_port(run)}/metrics",
        tokenizer_base_url=f"http://127.0.0.1:{ports['http'][0]}",
        model=served,
        endpoint=case.endpoint,
    )
    replay_fields = {
        "trace_type": case.trace_type,
        "trace_path": str(case.trace_path),
        "trace_same_agent_gap_scale": case.gap_scale,
        "trace_same_agent_gap_offset_seconds": 0.0,
        "interval_mode": "trace",
        "max_inflight_requests": case.max_inflight,
        "sample_seed": case.sample_seed,
        "request_timeout_seconds": 3600,
    }
    if case.trace_type == "tracelab":
        replay_fields.update(
            context_adjustment_mode="strict",
            context_micro_trim_max_tokens=64,
            context_micro_trim_max_ratio=0.005,
            prompt_calibration_tolerance_tokens=0,
        )
    values["replay"].update(replay_fields)
    path = run.out / "runtime-replay.yaml"
    path.write_text(yaml.safe_dump(values, sort_keys=False))
    return path


def _endpoint_uses_port_zero(value: str) -> bool:
    text = value.strip()
    return text.endswith(":0") or "*:0" in text


def _proto_fields(payload: bytes):
    """Yield ``(field_number, value)`` for a protobuf message.

    Varints stay ints. Length-delimited fields stay ``bytes``. Fixed32/64 are
    skipped as opaque slices. This only needs ``GetKvEventSourcesResponse``.
    """

    index = 0
    end = len(payload)
    while index < end:
        key, index = _read_varint(payload, index)
        field, wire = key >> 3, key & 7
        if wire == 0:
            value, index = _read_varint(payload, index)
            yield field, value
        elif wire == 2:
            length, index = _read_varint(payload, index)
            value = payload[index : index + length]
            index += length
            yield field, value
        elif wire == 5:
            index += 4
        elif wire == 1:
            index += 8
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")


def _read_varint(payload: bytes, index: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        if index >= len(payload):
            raise ValueError("truncated protobuf varint")
        byte = payload[index]
        index += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, index
        shift += 7
        if shift > 63:
            raise ValueError("protobuf varint is too long")


def _kv_event_endpoints_from_proto(payload: bytes) -> list[str]:
    """Pull ``endpoint`` and ``replay_endpoint`` out of ``GetKvEventSourcesResponse``."""

    found: list[str] = []
    for number, value in _proto_fields(payload):
        if number != 1 or not isinstance(value, (bytes, bytearray)):
            continue
        for inner, inner_val in _proto_fields(value):
            if inner not in (2, 4) or not isinstance(inner_val, (bytes, bytearray)):
                continue
            text = bytes(inner_val).decode()
            if text:
                found.append(text)
    return found


def _grpc_kv_endpoints(port: int) -> list[str]:
    """Read bound KV event addresses from vllm-rs ``Control.GetKvEventSources``."""

    try:
        import grpc
    except ImportError as exc:
        raise RuntimeError("grpc is required to read vllm-rs KV event sources") from exc
    target = f"127.0.0.1:{port}"
    channel = grpc.insecure_channel(target)
    try:
        call = channel.unary_unary(
            "/vllm.Control/GetKvEventSources",
            request_serializer=lambda _request: b"",
            response_deserializer=_kv_event_endpoints_from_proto,
        )
        return list(call(None, timeout=5))
    except grpc.RpcError as exc:
        raise RuntimeError(
            f"GetKvEventSources grpc://{target} failed: {exc.code().name} {exc.details()}"
        ) from exc
    finally:
        channel.close()


def _http_kv_endpoints(port: int) -> list[str]:
    url = f"http://127.0.0.1:{port}/kv_event_sources"
    try:
        response = httpx.get(url, timeout=5.0)
        response.raise_for_status()
        body = response.json()
    except (httpx.HTTPError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"{url} unavailable: {exc}") from exc
    found: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, child in node.items():
                if (
                    key in {"endpoint", "replay_endpoint"}
                    and isinstance(child, str)
                    and child
                ):
                    found.append(child)
                else:
                    walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(body)
    return found


def _require_resolved_kv_events(run: RouterPolicyStack) -> None:
    """Fail if a worker still advertises a KV event port of 0.

    gRPC workers (this suite) publish the bound address on
    ``Control.GetKvEventSources``. Their OpenAI HTTP port answers 404 for
    ``/kv_event_sources``.
    """

    ports = run.ports
    scheme = str(run.case.router.get("protocol", "grpc"))
    for i in range(run.case.worker_count):
        if scheme == "grpc":
            label = f"engine{i} grpc://127.0.0.1:{ports['grpc'][i]} GetKvEventSources"
            endpoints = _grpc_kv_endpoints(ports["grpc"][i])
        else:
            label = f"engine{i} http://127.0.0.1:{ports['http'][i]}/kv_event_sources"
            endpoints = _http_kv_endpoints(ports["http"][i])
        if not endpoints:
            raise RuntimeError(f"{label} returned no KV event endpoints")
        unresolved = [item for item in endpoints if _endpoint_uses_port_zero(item)]
        if unresolved:
            raise RuntimeError(f"{label} still advertises port 0: {unresolved}")


def snapshot(run: RouterPolicyStack, dest: Path, *, strict: bool = True) -> list[str]:
    """Scrape metrics; the final snapshot collects errors for calibration."""
    try:
        dest.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        if strict:
            raise
        return [f"metrics snapshot failed for {dest}: {exc}"]
    ports = run.ports
    endpoints = {
        f"engine{i}.prom": f"http://127.0.0.1:{ports['http'][i]}/metrics"
        for i in range(run.case.worker_count)
    }
    endpoints["router.prom"] = f"http://127.0.0.1:{metrics_port(run)}/metrics"
    errors = []
    for filename, url in endpoints.items():
        try:
            response = run.clients.get(url)
            response.raise_for_status()
            (dest / filename).write_text(response.text, encoding="utf-8")
        except (httpx.HTTPError, OSError) as exc:
            if strict:
                raise
            errors.append(f"metrics snapshot failed for {url}: {exc}")
    return errors


def run_router_policy_cell(
    case: RouterPolicyCase,
    *,
    replay_validator: ReplayValidator,
    out_dir: Path | None = None,
    run_suffix: str | None = None,
    baseline: BaselineAttempt | None = None,
) -> Path:
    """Start workers, router, and AgentX replay for one prepared case."""

    global _active
    os.environ["AGENTX_CASE_FILE"] = str(case.path.resolve())
    if run_suffix is None:
        run_suffix = cell_run_suffix()
    os.environ["AGENTX_RUN_SUFFIX"] = run_suffix
    model = str(prepare_model(case.model))
    print(f"[router_policy] Using local model snapshot {model}", flush=True)
    # P/D KV discovery matches the replay model against the worker's model ID.
    case = replace(
        case,
        model=model,
        served_model_name=model
        if case.prefill_count
        or case.router.get("competitor")
        or case.router.get("program_scheduling")
        else case.served_model_name,
    )
    run = open_cell(case, out_dir=out_dir)
    _active = run
    previous_handlers = {}
    try:
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[signum] = signal.signal(signum, interrupted)
        _run_cell(run, replay_validator=replay_validator, baseline=baseline)
    finally:
        _active = None
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
    return run.out


def _run_cell(
    run: RouterPolicyStack,
    *,
    replay_validator: ReplayValidator,
    baseline: BaselineAttempt | None,
) -> None:
    case = run.case
    settle = float(os.environ.get("AGENTX_PORT_SETTLE_SEC", "2"))
    if settle > 0:
        time.sleep(settle)
    allocate_ports(run)
    ports = run.ports
    if case.router.get("competitor") or case.router.get("program_scheduling"):
        run.env["PYTHONPATH"] = os.pathsep.join(
            filter(
                None,
                [
                    str(Path(__file__).resolve().parents[5]),
                    run.env.get("PYTHONPATH", os.environ.get("PYTHONPATH", "")),
                ],
            )
        )
        run.env.update(
            ROUTER_AGENTX_TARGET=case.router.get("competitor", "router"),
            ROUTER_PROGRAM_RETENTION=str(case.router.get("retention_seconds", 0)),
            ROUTER_REPLAY_MODEL=case.model,
            ROUTER_REPLAY_CONTEXT_LIMIT=str(case.per_worker["max_model_len"]),
            ROUTER_REPLAY_OUT=str(run.out.resolve()),
        )
    entry = run.out / "replay_entry.py"
    entry.write_text(
        """import asyncio
import os
import sys

from agentinfer.agentbench.replay.executor import ReplayExecutor
from agentinfer.agentbench.replay.transport import ReplayTransport
from agentinfer.agentcache.entrypoints.cli.main import main

_validate_tracelab_context = ReplayTransport.validate_tracelab_context

async def _validate_against_worker_http(self, plan, warmup_tokens):
    # Router /v1/models for grpc workers omits max_model_len. The library
    # check reads base_url, so this one call uses tokenizer_base_url.
    saved = self.upstream
    self.upstream = self.config.backend.resolved_tokenizer_base_url.rstrip("/")
    try:
        return await _validate_tracelab_context(self, plan, warmup_tokens)
    finally:
        self.upstream = saved

ReplayTransport.validate_tracelab_context = _validate_against_worker_http

if os.environ.get("ROUTER_AGENTX_TARGET"):
    from tests.python.e2e.perf.router_policy.agentx_replay import install
    install()

_delay = float(os.environ.get("AGENTX_TASK_STAGGER", "0") or 0)
if os.environ.get("AGENTX_TASK_WAVES") == "1":
    async def execute(self):
        width = self.config.experiment.max_concurrency
        tasks = self.plan.tasks
        results = []
        for start in range(0, len(tasks), width):
            wave = tasks[start : start + width]
            results.extend(await asyncio.gather(*(self._execute_task(task) for task in wave)))
        return tuple(results)

    ReplayExecutor.execute = execute
    print("Replay uses session waves", flush=True)
elif _delay > 0:
    async def execute(self):
        semaphore = asyncio.Semaphore(self.config.experiment.max_concurrency)

        async def bounded(index, task):
            await asyncio.sleep(index * _delay)
            async with semaphore:
                return await self._execute_task(task)

        return tuple(await asyncio.gather(*(bounded(i, t) for i, t in enumerate(self.plan.tasks))))
    ReplayExecutor.execute = execute
    print(f"STAGGER {_delay}s per session", flush=True)

raise SystemExit(main(["vllm", *sys.argv[1:]]))
"""
    )
    config = runtime_config(run)
    configured_ports = ports.copy()
    started = time.monotonic()
    try:
        try:
            competitor = case.router.get("competitor")
            if not competitor:
                preflight_router_bin(case.router_bin)
            start_workers(run)
            if ports != configured_ports:
                config = runtime_config(run)
            if competitor in (None, "dynamo"):
                _require_resolved_kv_events(run)
            print(f"ENGINES_READY {time.monotonic() - started:.0f}s", flush=True)
            release_router_port_holders(run.port_holders, case.worker_count)
            if competitor in ("smg", "dynamo"):
                from tests.python.e2e.perf.router_policy.competitors.launch import (
                    external_router_command,
                )

                router_argv = external_router_command(run)
            else:
                router_argv = router_command(run)
            router_log = run.out / "router.log"
            Path(str(router_log) + ".command.json").write_text(
                json.dumps(router_argv, indent=2), encoding="utf-8"
            )
            run.stack.append(
                launch_router(
                    router_argv,
                    router_url=f"http://127.0.0.1:{ports['router']}",
                    env=run.env,
                    timeout=180,
                    log_prefix="router_policy",
                    log_path=router_log,
                )
            )
            if competitor:
                from tests.python.e2e.perf.router_policy.competitors.launch import (
                    wait_competitor_ready,
                )

                wait_competitor_ready(run)
            print(f"ROUTER_READY {time.monotonic() - started:.0f}s", flush=True)
        except (OSError, RuntimeError, TimeoutError) as exc:
            cleanup(run)
            print_failure_diagnostics(run, hint=str(exc))
            raise SystemExit(1) from exc
        snapshot(run, run.out / "before")
        result = run.out / "result"
        if result.exists():
            shutil.rmtree(result)
        run.replay_proc = _start_replay(
            run,
            [
                case.python,
                "-X",
                "faulthandler",
                "-u",
                str(entry),
                "bench",
                "serve",
                "--agentinfer",
                "replay",
                "--config",
                str(config),
                "--result-dir",
                str(result),
            ],
            run.out / "replay.log",
        )
        replay = run.replay_proc

        def engines_busy():
            total = 0
            metric_name = (
                "smg_servicer_requests_active"
                if case.router.get("competitor") == "smg"
                else "vllm:num_requests_running"
            )
            for i in range(case.worker_count):
                try:
                    txt = httpx.get(
                        f"http://127.0.0.1:{ports['http'][i]}/metrics", timeout=2.0
                    ).text
                except Exception:
                    return None
                found = False
                for line in txt.splitlines():
                    if line.split("{")[0].split(" ")[0].strip() == metric_name:
                        try:
                            total += int(float(line.split()[-1]))
                            found = True
                        except (ValueError, IndexError):
                            pass
                if not found and case.router.get("competitor"):
                    return None
            return total

        tick = 0
        stalled = False
        progress_file = result / "requests.jsonl"
        last_size = -1
        last_progress = time.monotonic()
        while replay.poll() is None:
            time.sleep(10)
            tick += 1
            try:
                size = progress_file.stat().st_size
            except OSError:
                size = 0
            if size != last_size:
                last_size = size
                last_progress = time.monotonic()
            else:
                idle_for = time.monotonic() - last_progress
                if case.stall_secs > 0 and idle_for > case.stall_secs:
                    stalled = True
                    print(
                        f"STALL no progress for {idle_for:.0f}s, terminating replay",
                        flush=True,
                    )
                elif idle_for > case.idle_secs and engines_busy() == 0:
                    stalled = True
                    print(
                        f"STALL no progress for {idle_for:.0f}s, all engines idle, terminating replay",
                        flush=True,
                    )
                if stalled:
                    graceful_stop(replay, 60, process_group=True, kill_grace=15)
                    break
            if tick % 6 == 0:
                try:
                    snapshot(run, run.out / "metrics" / f"{tick * 10:05}")
                except Exception as exc:
                    print(f"SNAPSHOT_FAIL {exc}", flush=True)
                replay_lines = 0
                if progress_file.is_file():
                    replay_lines = sum(
                        1
                        for line in progress_file.read_text(
                            encoding="utf-8", errors="replace"
                        ).splitlines()
                        if line.strip()
                    )
                running = engines_busy()
                tick_extra = f" replay_ok={replay_lines}"
                if running is not None:
                    tick_extra += f" engines_running={running}"
                print(f"TICK {tick * 10}s{tick_extra}", flush=True)
        try:
            replay.wait(timeout=120)
        except subprocess.TimeoutExpired:
            graceful_stop(replay, 30, process_group=True, kill_grace=15)
        snapshot_errors = snapshot(run, run.out / "after", strict=False)
        replay_rc = replay.returncode
        if replay_rc not in (0, None):
            print(f"REPLAY exit code {replay_rc}", flush=True)
        cleanup(run)
        write_calibration(
            run,
            replay_validator=replay_validator,
            result_dir=result,
            replay_rc=replay_rc,
            wall_seconds=time.monotonic() - started,
            stalled=stalled,
            snapshot_errors=snapshot_errors,
            baseline=baseline,
        )
    finally:
        cleanup(run)
