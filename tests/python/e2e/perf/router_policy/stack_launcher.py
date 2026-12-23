"""Launch workers, the router, and replay for one router_policy cell.

Flow:
  1. Prepare the local model snapshot.
  2. Start vLLM workers (engines).
  3. Wait until every worker passes HTTP /health.
  4. Start vllm-router (worker URLs + routing policy for this cell).
  5. Wait until router passes HTTP /health.
  6. Run agentinfer replay bench against the router.

The gRPC policy matrix uses TraceLab for merged and AgentX for split workers.
HTTP Program comparisons replay the same 16 serial AgentX sessions in both layouts.
Replay executes the selected plan and writes
``result/requests.jsonl`` (per-request TTFT/latency — analysis output, not the bench input).

Configuration: ``AGENTX_CASE_FILE`` points to one self-contained case JSON
(``cases/<policy>.json`` with ``runtime``, ``workers``, ``router_params``,
and ``benchmark_params.max-concurrency``).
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
from tests.python.helpers.process import (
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
    vllm_serve_cmd,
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


def interrupted(*_):
    if _active is not None:
        cleanup(_active)
    raise SystemExit(130)


# Outside the usual ephemeral range, so bind(0) during model load does not
# take the worker's KV event or handshake ports after releasing the holders.
_WORKER_PORT_FIRST = 25100
_WORKER_PORT_LAST = 25299


def _reserve_worker_port(holders: list[socket.socket | None]) -> int:
    """Bind one free port in ``25100-25299`` and keep the socket in ``holders``."""

    for port in range(_WORKER_PORT_FIRST, _WORKER_PORT_LAST + 1):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            sock.close()
            continue
        holders.append(sock)
        return port
    raise RuntimeError(
        f"no free worker port in {_WORKER_PORT_FIRST}-{_WORKER_PORT_LAST}"
    )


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


def allocate_ports(run: RouterPolicyStack) -> None:
    """Reserve HTTP, gRPC, router, KV event, and engine handshake ports.

    This vLLM build echoes ``kv_events_config`` unchanged. ``tcp://*:0``
    therefore comes back from ``GetKvEventSources`` as port 0, which the
    router rejects. PUB and replay use a free port in 25100-25299 instead.
    Those sockets stay held until the matching worker process is started.
    """

    release_all_port_holders(run.port_holders)
    release_all_port_holders(run.kv_port_holders)
    release_all_port_holders(run.handshake_port_holders)
    release_all_port_holders(run.nixl_port_holders)
    n = run.case.worker_count
    holders = run.port_holders
    alloc: dict[str, Any] = {"http": [reserve_port(holders) for _ in range(n)]}
    if run.case.router.get("protocol") == "http":
        # The shared release helpers expect one gRPC slot per worker.
        holders.extend([None] * n)
    else:
        alloc["grpc"] = [reserve_port(holders) for _ in range(n)]
    alloc["router"] = reserve_port(holders)
    alloc["metrics"] = reserve_port(holders)
    if run.case.prefill_count:
        alloc["nixl_side"] = [reserve_port(run.nixl_port_holders) for _ in range(n)]
    if "grpc" in alloc:
        alloc["kv_pub"], alloc["kv_replay"] = [], []
        for _ in range(n):
            alloc["kv_pub"].append(_reserve_worker_port(run.kv_port_holders))
            alloc["kv_replay"].append(_reserve_worker_port(run.kv_port_holders))
        # Parallel vLLM frontends can otherwise pick the same temporary port.
        alloc["handshake"] = [
            _reserve_worker_port(run.handshake_port_holders) for _ in range(n)
        ]
    run.ports = alloc


def engine_command(run: RouterPolicyStack, i: int):
    pw = run.case.per_worker
    ports = run.ports
    # Merge the suite defaults before adding per-process endpoints and roles.
    engine: dict[str, Any] = {
        "tensor_parallel_size": 1,
        "max_model_len": 262144,
        "max_num_seqs": 16,
        "max_num_batched_tokens": 32768,
        "enable_prefix_caching": True,
        "prefix_caching_hash_algo": "sha256_cbor",
        "dtype": "bfloat16",
        "kv_cache_memory_bytes": 107374182400,
        "safetensors_load_strategy": "prefetch",
        **pw,
    }
    # CPU offload is a suite setting, not a vLLM CLI flag.
    cpu_bytes = int(engine.pop("cpu_kv_bytes", 0))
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
    if run.case.router.get("protocol") == "http":
        # Stock Python vLLM serves HTTP P/D with NIXL. These cache_aware
        # comparisons need no KV event publisher or gRPC discovery endpoint.
        engine.setdefault("enable_prompt_tokens_details", True)
        return vllm_serve_cmd(
            "vllm",
            run.case.model,
            host="127.0.0.1",
            port=ports["http"][i],
            served_model_name=run.case.served_model_name,
            **engine,
        )
    engine["kv_events_config"] = {
        "enable_kv_cache_events": True,
        "publisher": "zmq",
        "endpoint": f"tcp://127.0.0.1:{ports['kv_pub'][i]}",
        "replay_endpoint": f"tcp://127.0.0.1:{ports['kv_replay'][i]}",
        "buffer_steps": 10000,
        # vLLM 0.30 has no instance_topic option; use a fresh topic per start.
        "topic": uuid4().hex,
    }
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
    """Launch all workers before waiting for health, sharing one startup deadline."""
    case, ports = run.case, run.ports
    deadline = time.monotonic() + timeout
    workers = []
    try:
        for i in range(case.worker_count):
            release_worker_port_holders(run.port_holders, i, case.worker_count)
            _release_kv_port_holders(run, i)
            worker_env = run.env | {"CUDA_VISIBLE_DEVICES": run.gpus[i]}
            if case.router.get("protocol") == "http":
                worker_env["VLLM_USE_RUST_FRONTEND"] = "0"
            if case.prefill_count:
                run.nixl_port_holders[i].close()
                run.nixl_port_holders[i] = None
                worker_env.update(
                    VLLM_NIXL_SIDE_CHANNEL_HOST="127.0.0.1",
                    VLLM_NIXL_SIDE_CHANNEL_PORT=str(ports["nixl_side"][i]),
                    UCX_TLS=os.environ.get("UCX_TLS", "all"),
                )
            worker_cmd = engine_command(run, i)
            worker_log = run.out / f"engine{i}.log"
            Path(str(worker_log) + ".command.json").write_text(
                json.dumps(worker_cmd, indent=2), encoding="utf-8"
            )
            if run.handshake_port_holders:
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
                    f"http://127.0.0.1:{ports['http'][i]}/health",
                    worker.proc,
                    worker.label,
                )
                for i, worker in enumerate(workers)
            ],
            max(0, deadline - time.monotonic()),
            prefix="router_policy",
        )
    except Exception:
        cleanup(run)
        raise


def router_command(run: RouterPolicyStack):
    params = {
        "worker_startup_timeout_secs": 60,
        "worker_startup_check_interval": 1,
        "policy": run.case.policy,
        **run.case.router,
    }
    ports = run.ports
    # Protocol selects worker endpoints. kv_aware_aff is a suite policy alias.
    scheme = params.pop("protocol", "grpc")
    if params["policy"] == "kv_aware_aff":
        params["policy"] = "kv_aware"
    urls = [f"{scheme}://127.0.0.1:{port}" for port in ports[scheme]]
    prefill_count = run.case.prefill_count
    cmd = router_cmd(
        run.case.router_bin,
        host="127.0.0.1",
        port=ports["router"],
        worker_urls=urls if not prefill_count else None,
        vllm_pd_disaggregation=bool(prefill_count),
        kv_connector="nixl" if prefill_count else None,
        prometheus_host="127.0.0.1",
        prometheus_port=ports["metrics"],
        **params,
    )

    if prefill_count:
        for url in urls[:prefill_count]:
            cmd.extend(["--prefill", url])
        for url in urls[prefill_count:]:
            cmd.extend(["--decode", url])
    return cmd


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
        metrics_url=f"http://127.0.0.1:{ports['metrics']}/metrics",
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


def _require_resolved_kv_events(run: RouterPolicyStack) -> None:
    """Check the bound ZMQ endpoints advertised by each gRPC worker."""

    for i, port in enumerate(run.ports.get("grpc", [])):
        label = f"engine{i} grpc://127.0.0.1:{port} GetKvEventSources"
        endpoints = _grpc_kv_endpoints(port)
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
    endpoints["router.prom"] = f"http://127.0.0.1:{ports['metrics']}/metrics"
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
        served_model_name=model if case.prefill_count else case.served_model_name,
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


def _write_replay_entry(run: RouterPolicyStack) -> Path:
    # Include identical hints in both arms. Never inherit a hint in other cells.
    run.env["AGENTX_RETENTION_SECONDS"] = (
        str(run.case.kv_retention_ttl_seconds) if run.case.program_arm else ""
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

if os.environ.get("AGENTX_RETENTION_SECONDS"):
    import json

    _retention_seconds = float(os.environ["AGENTX_RETENTION_SECONDS"])
    _body = ReplayTransport._body

    def _with_retention(self, task, node, prompt):
        body = _body(self, task, node, prompt)
        context = json.loads(body["vllm_xargs"]["agentic_context"])
        # The pinned AgentX windows have exactly one serial actor per task.
        more = node.runtime_request_id != task.requests[-1].runtime_request_id
        context["expected_resume"] = more
        context["kv_retention_ttl_seconds"] = _retention_seconds if more else 0.0
        body["vllm_xargs"]["agentic_context"] = json.dumps(context)
        return body

    ReplayTransport._body = _with_retention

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
    return entry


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
    entry = _write_replay_entry(run)
    config = runtime_config(run)
    (run.out / "ports.json").write_text(json.dumps(ports, indent=2))

    started = time.monotonic()
    try:
        try:
            preflight_router_bin(case.router_bin)
            start_workers(run)
            _require_resolved_kv_events(run)
            print(f"ENGINES_READY {time.monotonic() - started:.0f}s", flush=True)
            release_router_port_holders(run.port_holders, case.worker_count)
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
            for i in range(case.worker_count):
                try:
                    txt = httpx.get(
                        f"http://127.0.0.1:{ports['http'][i]}/metrics", timeout=2.0
                    ).text
                except Exception:
                    return None
                for line in txt.splitlines():
                    if line.split("{")[0].strip() == "vllm:num_requests_running":
                        try:
                            total += int(float(line.split()[-1]))
                        except (ValueError, IndexError):
                            pass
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
