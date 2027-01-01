"""CPU checks for router policy workers and the pinned replay configuration."""

import io
import json
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import httpx
import yaml

from tests.python.e2e.perf.router_policy import case_loader, log_summary, stack_launcher
from tests.python.e2e.perf.router_policy.stack_launcher import (
    allocate_ports,
    cleanup,
    engine_command,
    open_cell,
    runtime_config,
    snapshot,
    start_workers,
)
from tests.python.helpers import process as process_helpers
from tests.python.helpers import ports as port_helpers

pytestmark = [pytest.mark.ready, pytest.mark.cpu]
SUITE = Path(__file__).parents[1] / "e2e/perf/router_policy"


@pytest.fixture
def replay_dependencies(tmp_path, monkeypatch):
    package = tmp_path / "vllm"
    package.mkdir()
    (package / "vllm-rs").touch()
    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(__file__=str(package / "__init__.py"))
    )
    monkeypatch.setattr(
        case_loader,
        "packaged_replay_agentx_yaml",
        lambda trace_type: tmp_path / "replay.yaml",
    )


@pytest.fixture(
    params=(
        "pd_merge_cache_aware",
        "pd_merge_kv_aware",
        "pd_merge_kv_aware_affinity",
        "pd_disagg_cache_aware",
        "pd_disagg_kv_aware",
        "pd_disagg_kv_aware_bypass_baseline",
        "pd_disagg_kv_aware_bypass",
    )
)
def worker_case(request, replay_dependencies):
    return case_loader.load_router_policy_case(
        SUITE / "cases" / f"{request.param}.json"
    )


def test_router_policy_workers_use_portable_kv_hashes(worker_case):
    count = worker_case.worker_count
    ports = {
        name: [base + i for i in range(count)]
        for name, base in (
            ("http", 31000),
            ("grpc", 32000),
            ("kv_pub", 33000),
            ("kv_replay", 34000),
            ("handshake", 35000),
        )
    }
    run = SimpleNamespace(case=worker_case, ports=ports)
    topics = []
    for i in range(count):
        argv = engine_command(run, i)
        frontend = argv[: argv.index("--")]
        engine = argv[argv.index("--") + 1 :]
        assert frontend[frontend.index("--handshake-port") + 1] == str(
            ports["handshake"][i]
        )
        assert "--prefix-caching-hash-algo" not in frontend
        assert engine[engine.index("--prefix-caching-hash-algo") + 1] == "sha256_cbor"
        assert "--enable-prefix-caching" in engine
        events = json.loads(engine[engine.index("--kv-events-config") + 1])
        assert events["enable_kv_cache_events"] is True
        assert events["publisher"] == "zmq"
        assert events["endpoint"] == f"tcp://127.0.0.1:{ports['kv_pub'][i]}"
        assert events["replay_endpoint"] == f"tcp://127.0.0.1:{ports['kv_replay'][i]}"
        assert events["topic"]
        assert "instance_topic" not in events  # Not available in vLLM 0.30.0.
        topics.append(events["topic"])
        if worker_case.prefill_count:
            transfer = json.loads(engine[engine.index("--kv-transfer-config") + 1])
            assert transfer["kv_role"] == (
                "kv_producer" if i < worker_case.prefill_count else "kv_consumer"
            )
    assert len(set(topics)) == count
    restarted = engine_command(run, 0)
    events = json.loads(restarted[restarted.index("--kv-events-config") + 1])
    assert events["topic"] not in topics


def test_pd_bypass_matches_kv_replay_except_for_bypass_flags(replay_dependencies):
    ports = {"router": 30000, "metrics": 30001, "grpc": [31000, 31001, 31002, 31003]}

    def load(scenario):
        path = SUITE / "cases" / f"{scenario}.json"
        case = case_loader.load_router_policy_case(path)
        assert case.scenario == scenario
        return case_loader.load_case(path), stack_launcher.router_command(
            SimpleNamespace(case=case, ports=ports)
        )

    off, off_cmd = load("pd_disagg_kv_aware_bypass_baseline")
    on, on_cmd = load("pd_disagg_kv_aware_bypass")
    for field in ("runtime", "workers", "benchmark_params"):
        assert on[field] == off[field]
    assert off_cmd[off_cmd.index("--policy") + 1] == "kv_aware"
    assert not any(arg.startswith("--pd-bypass") for arg in off_cmd)
    for flag, value in (
        ("--pd-bypass-policy", "short_suffix"),
        ("--pd-bypass-d-max-tokens", "4096"),
    ):
        index = on_cmd.index(flag)
        assert on_cmd[index + 1] == value
        del on_cmd[index : index + 2]
    assert on_cmd == off_cmd


@pytest.mark.parametrize(
    "source,downloads",
    [("local", 0), ("cached", 0), ("cold", 1), ("partial", 1), ("incomplete", 2)],
)
@pytest.mark.parametrize(
    "scenario,serve_snapshot_path",
    [
        ("pd_merge_cache_aware", False),
        ("pd_disagg_cache_aware", True),
        ("pd_disagg_kv_aware", True),
    ],
)
def test_case_prepares_a_local_model_before_worker_start(
    source, downloads, scenario, serve_snapshot_path, tmp_path, monkeypatch
):
    model_id = "Qwen/Qwen3-4B-Instruct-2507"
    pinned_revision = "cdbee75f17c01a7cc42f958dc650907174af0554"
    snapshot = tmp_path / "model"
    snapshot.mkdir()
    shard = snapshot / (
        "model.safetensors" if source == "local" else "model-00001-of-00001.safetensors"
    )

    def write_snapshot(*, with_shard):
        filenames = ["config.json", "tokenizer.json"]
        if source != "local":
            filenames.extend(["tokenizer_config.json", "generation_config.json"])
            (snapshot / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"weight": shard.name}}), encoding="utf-8"
            )
        for name in filenames:
            (snapshot / name).write_text("{}", encoding="utf-8")
        if with_shard:
            shard.touch()

    if source != "cold":
        write_snapshot(with_shard=source in ("local", "cached"))

    calls = []
    expected_calls = [] if source == "local" else ["cache"] + ["download"] * downloads

    def cache_lookup(repo_id, filename, *, revision):
        assert (repo_id, filename, revision) == (
            model_id,
            "config.json",
            pinned_revision,
        )
        calls.append("cache")
        config = snapshot / filename
        return str(config) if config.is_file() else None

    def download(*, repo_id, revision):
        assert repo_id == model_id
        assert revision == pinned_revision
        calls.append("download")
        write_snapshot(with_shard=source != "incomplete")
        return str(snapshot)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(
            snapshot_download=download, try_to_load_from_cache=cache_lookup
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub.errors",
        SimpleNamespace(LocalEntryNotFoundError=FileNotFoundError),
    )
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.delenv("VLLM_ROUTER_MODEL", raising=False)
    served_name = model_id
    if source == "local":
        served_name = "local-model"
        monkeypatch.setenv("MODEL", str(snapshot))
        monkeypatch.setenv("VLLM_ROUTER_MODEL", served_name)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setattr(case_loader, "_vllm_rs_bin", lambda: "vllm-rs")
    replay_template = tmp_path / "replay.yaml"
    replay_template.write_text(
        yaml.safe_dump({"experiment": {}, "backend": {}, "replay": {}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        case_loader,
        "packaged_replay_agentx_yaml",
        lambda trace_type: replay_template,
    )
    monkeypatch.setenv("AGENTX_CASE_FILE", "")
    monkeypatch.setenv("AGENTX_RUN_SUFFIX", "")
    monkeypatch.setattr(case_loader.time, "sleep", lambda _: None)

    def check_worker_start(run, *, replay_validator, baseline):
        try:
            assert shard.is_file()
            assert calls == expected_calls
            snapshot_path = str(snapshot.resolve())
            expected_name = snapshot_path if serve_snapshot_path else served_name
            assert run.env["VLLM_ROUTER_MODEL"] == snapshot_path
            run.ports = {
                name: [base + i for i in range(run.case.worker_count)]
                for name, base in (
                    ("http", 31000),
                    ("grpc", 32000),
                    ("kv_pub", 33000),
                    ("kv_replay", 34000),
                    ("handshake", 35000),
                )
            }
            run.ports.update(router=30000, metrics=30001)
            for worker in range(run.case.worker_count):
                argv = engine_command(run, worker)
                assert argv[2] == snapshot_path
                assert argv[argv.index("--served-model-name") + 1] == expected_name
            replay = yaml.safe_load(runtime_config(run).read_text(encoding="utf-8"))
            assert replay["backend"]["model"] == expected_name
        finally:
            run.clients.close()

    monkeypatch.setattr(stack_launcher, "_run_cell", check_worker_start)
    out = tmp_path / "cell"
    case = case_loader.load_router_policy_case(SUITE / "cases" / f"{scenario}.json")
    if source == "incomplete":
        with pytest.raises(FileNotFoundError, match=shard.name):
            stack_launcher.run_router_policy_cell(
                case, replay_validator=lambda *args: None, out_dir=out
            )
        assert calls == expected_calls
        assert not out.exists()
    else:
        assert (
            stack_launcher.run_router_policy_cell(
                case, replay_validator=lambda *args: None, out_dir=out
            )
            == out
        )


@pytest.mark.parametrize(
    "missing_file", ["tokenizer_config.json", "chat_template.jinja"]
)
@pytest.mark.parametrize("repair_cache", [True, False], ids=["repaired", "incomplete"])
def test_custom_hub_snapshot_checks_revision_files_before_worker_start(
    missing_file, repair_cache, tmp_path, monkeypatch
):
    model = f"example/{tmp_path.name}"
    revision = "a" * 40
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    cached_files = ("config.json", "tokenizer.json", "model.safetensors")
    for name in cached_files:
        (snapshot / name).touch()

    metadata = Mock(
        return_value=SimpleNamespace(
            sha=revision,
            siblings=[
                SimpleNamespace(rfilename=name)
                for name in (*cached_files, missing_file)
            ],
        )
    )
    cached = Mock(return_value=str(snapshot / "config.json"))

    def download(*, repo_id, revision):
        if repair_cache:
            (snapshot / missing_file).touch()
        return str(snapshot)

    snapshot_download = Mock(side_effect=download)
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(
            HfApi=lambda: SimpleNamespace(model_info=metadata),
            try_to_load_from_cache=cached,
            snapshot_download=snapshot_download,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub.errors",
        SimpleNamespace(LocalEntryNotFoundError=FileNotFoundError),
    )
    monkeypatch.setenv("MODEL", model)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("AGENTX_CASE_FILE", "")
    monkeypatch.setenv("AGENTX_RUN_SUFFIX", "")
    monkeypatch.setattr(case_loader, "_vllm_rs_bin", lambda: "vllm-rs")
    monkeypatch.setattr(
        case_loader, "packaged_replay_agentx_yaml", lambda _: tmp_path / "replay.yaml"
    )
    monkeypatch.setattr(case_loader.time, "sleep", lambda _: None)
    case = case_loader.load_router_policy_case(
        SUITE / "cases/pd_merge_cache_aware.json"
    )

    def run_workers(run, *, replay_validator, baseline):
        with run.clients:
            assert (snapshot / missing_file).is_file()
            assert run.case.model == str(snapshot.resolve())
            assert run.case.served_model_name == case.served_model_name

    start = Mock(side_effect=run_workers)
    monkeypatch.setattr(stack_launcher, "_run_cell", start)
    if repair_cache:
        for name in ("first", "second"):
            stack_launcher.run_router_policy_cell(
                case, replay_validator=Mock(), out_dir=tmp_path / name
            )
        assert start.call_count == 2
        snapshot_download.assert_called_once_with(repo_id=model, revision=revision)
    else:
        with pytest.raises(FileNotFoundError, match=missing_file):
            stack_launcher.run_router_policy_cell(
                case, replay_validator=Mock(), out_dir=tmp_path / "failed"
            )
        start.assert_not_called()
        assert snapshot_download.call_count == 2

    metadata.assert_called_once_with(model, expand=["sha", "siblings"])
    assert all(
        call.args == (model, "config.json") and call.kwargs == {"revision": revision}
        for call in cached.call_args_list
    )
    assert all(
        call.kwargs == {"repo_id": model, "revision": revision}
        for call in snapshot_download.call_args_list
    )


def test_router_policy_worker_env_keeps_full_block_hashes(
    worker_case, tmp_path, monkeypatch
):
    monkeypatch.setenv("VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    run = open_cell(worker_case, out_dir=tmp_path)
    try:
        assert run.env["VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES"] == "0"
        assert run.env["AGENTX_TASK_WAVES"] == (
            "1" if worker_case.prefill_count else "0"
        )
    finally:
        run.clients.close()


@pytest.mark.parametrize("configured", [False, True], ids=["unset", "configured"])
def test_worker_cache_environment_is_preserved(
    worker_startup, tmp_path, monkeypatch, configured
):
    directories = ("XDG_CACHE_HOME", "HF_HOME", "VLLM_CACHE_ROOT", "TRITON_CACHE_DIR")
    for name in directories:
        if configured:
            monkeypatch.setenv(name, str(tmp_path / "mounted" / name))
        else:
            monkeypatch.delenv(name, raising=False)
    run, processes, _ = worker_startup
    start_workers(run)
    for process in processes:
        for name in directories:
            assert name not in run.env
            if configured:
                assert process.env[name] == str(tmp_path / "mounted" / name)
            else:
                assert name not in process.env


@pytest.fixture
def worker_startup(worker_case, tmp_path, monkeypatch):
    processes, health_checks = [], []

    class Worker:
        def __init__(self, command, **kwargs):
            self.stdout = io.StringIO("")
            self.returncode = None
            self.env = kwargs["env"]
            processes.append(self)

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

        def kill(self):
            self.returncode = -9

    def health(url, **kwargs):
        assert len(processes) == worker_case.worker_count, (
            "health check blocked launch of the remaining workers"
        )
        health_checks.append(url)
        return True

    monkeypatch.setattr(subprocess, "Popen", Worker)
    monkeypatch.setattr(process_helpers, "_http_ok", health)
    monkeypatch.setattr(
        process_helpers, "owns_listener", lambda *args: True, raising=False
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    run = open_cell(worker_case, out_dir=tmp_path)
    allocate_ports(run)
    try:
        yield run, processes, health_checks
    finally:
        cleanup(run)
        run.clients.close()


def test_smg_readiness_shares_worker_deadline(worker_startup, monkeypatch):
    from tests.python.e2e.perf.router_policy.competitors import launch

    run, _, health_checks = worker_startup
    monkeypatch.setitem(run.case.router, "competitor", "smg")
    verify = Mock()
    monkeypatch.setattr(launch, "verify_workers", verify)
    before = stack_launcher.time.monotonic()
    start_workers(run, timeout=180)
    after = stack_launcher.time.monotonic()
    assert all(url.endswith("/metrics") for url in health_checks)
    verify.assert_called_once()
    assert before + 180 <= verify.call_args.kwargs["deadline"] <= after + 180


def test_worker_startup_launches_all_gpus_before_waiting(worker_startup, monkeypatch):
    run, processes, health_checks = worker_startup
    monkeypatch.delenv("MIMALLOC_ALLOW_THP", raising=False)
    monkeypatch.setenv("UCX_TLS", "tcp,self")
    handshake_ports = run.ports["handshake"]
    assert len(set(handshake_ports)) == run.case.worker_count
    assert [holder.getsockname()[1] for holder in run.handshake_port_holders] == (
        handshake_ports
    )
    start_workers(run)
    assert all(holder is None for holder in run.handshake_port_holders)
    assert health_checks == [
        f"http://127.0.0.1:{port}/health" for port in run.ports["http"]
    ]
    assert [proc.env["CUDA_VISIBLE_DEVICES"] for proc in processes] == run.gpus
    assert all(proc.env["UCX_TLS"] == "tcp,self" for proc in processes)
    assert all(proc.env["MIMALLOC_ALLOW_THP"] == "0" for proc in processes)
    assert all(proc.poll() is None for proc in processes)


def test_worker_startup_timeout_cleans_up_every_started_process(worker_startup):
    run, processes, health_checks = worker_startup
    with pytest.raises(TimeoutError, match="not ready"):
        start_workers(run, timeout=0)
    assert len(processes) == run.case.worker_count
    assert not health_checks
    assert all(proc.poll() is not None for proc in processes)
    assert not run.stack
    assert not run.port_holders
    assert not run.kv_port_holders
    assert not run.handshake_port_holders
    assert not run.nixl_port_holders


@pytest.mark.parametrize("failures", [1, 3])
def test_bind_collision_retries_with_new_leased_ports(
    worker_startup, monkeypatch, failures
):
    run, processes, _ = worker_startup
    original = subprocess.Popen
    previous_ports = {
        port
        for value in run.ports.values()
        for port in (value if isinstance(value, list) else [value])
    }
    ports_reference = run.ports

    def spawn(*args, **kwargs):
        process = original(*args, **kwargs)
        if len(processes) <= failures:
            process.stdout = io.StringIO(
                "failed to bind listener: Address already in use (os error 98)\n"
            )
            process.returncode = 1
        return process

    monkeypatch.setattr(subprocess, "Popen", spawn)
    if failures == 3:
        with pytest.raises(process_helpers.WorkerStartupError):
            start_workers(run)
        assert len(processes) == 3
        assert not run.stack
        assert all(process.poll() is not None for process in processes)
    else:
        # Readiness asserts that the entire current GPU batch was launched first.
        monkeypatch.setattr(
            process_helpers,
            "_http_ok",
            lambda _: len(processes) == run.case.worker_count + 1,
        )
        start_workers(run)
        assert len(processes) == run.case.worker_count + 1
        assert run.ports is ports_reference
        assert previous_ports.isdisjoint(
            port
            for value in run.ports.values()
            for port in (value if isinstance(value, list) else [value])
        )
        assert json.loads((run.out / "ports.json").read_text()) == run.ports
        assert "Address already in use" in (
            run.out / "engine0.log.attempt-1"
        ).read_text(encoding="utf-8")
        for i in range(run.case.worker_count):
            command = json.loads((run.out / f"engine{i}.log.command.json").read_text())
            assert command[command.index("--port") + 1] == str(run.ports["http"][i])


def test_non_bind_worker_failure_is_not_retried(worker_startup, monkeypatch):
    run, processes, _ = worker_startup
    original = subprocess.Popen

    def spawn(*args, **kwargs):
        process = original(*args, **kwargs)
        process.stdout = io.StringIO("CUDA out of memory\n")
        process.returncode = 1
        return process

    monkeypatch.setattr(subprocess, "Popen", spawn)
    with pytest.raises(process_helpers.WorkerStartupError):
        start_workers(run)
    assert len(processes) == 1
    assert not run.stack


def test_live_worker_with_bind_warning_times_out_without_retry(
    worker_startup, monkeypatch
):
    run, processes, _ = worker_startup
    original = subprocess.Popen

    def spawn(*args, **kwargs):
        process = original(*args, **kwargs)
        process.stdout = io.StringIO("warning: address already in use\n")
        return process

    monkeypatch.setattr(subprocess, "Popen", spawn)
    with pytest.raises(TimeoutError):
        start_workers(run, timeout=0)
    assert len(processes) == run.case.worker_count


def test_bind_retry_preserves_the_original_startup_deadline(
    worker_startup, monkeypatch
):
    run, processes, _ = worker_startup
    original = subprocess.Popen
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(stack_launcher.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(process_helpers, "_http_ok", lambda _: True)

    def spawn(*args, **kwargs):
        process = original(*args, **kwargs)
        if len(processes) == 1:
            process.stdout = io.StringIO("Address already in use\n")
            process.returncode = 1
            clock.now = 2.0
        else:
            clock.now = 4.0
        return process

    monkeypatch.setattr(subprocess, "Popen", spawn)
    with pytest.raises(TimeoutError):
        start_workers(run, timeout=3)
    assert len(processes) == run.case.worker_count + 1


def test_worker_port_leases_outlive_the_tcp_holders(worker_startup, monkeypatch):
    run, _, _ = worker_startup
    port = run.ports["http"][0]
    spare = port_helpers.find_available_port()
    process_helpers.release_all_port_holders(run.port_holders)
    monkeypatch.setattr(port_helpers, "_port_candidates", lambda: [port, spare])
    with port_helpers.reserve_available_ports(1) as selected:
        assert selected == [spare]
    cleanup(run)
    with port_helpers.reserve_available_ports(1) as selected:
        assert selected == [port]


def test_bind_collision_recovers_with_real_cpu_workers(tmp_path, monkeypatch):
    script = tmp_path / "cpu_worker.py"
    script.write_text(
        """import socket, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
    def log_message(self, *args):
        pass
class Server(HTTPServer):
    allow_reuse_address = False
try:
    server = Server(('127.0.0.1', int(sys.argv[1])), Handler)
    grpc = socket.socket()
    grpc.bind(('127.0.0.1', int(sys.argv[2])))
    grpc.listen()
except OSError as error:
    print(f'worker bind failed: {error}', flush=True)
    raise SystemExit(1)
server.serve_forever()
""",
        encoding="utf-8",
    )
    run = stack_launcher.RouterPolicyStack(
        case=SimpleNamespace(worker_count=2, prefill_count=0),
        out=tmp_path,
        env={},
        gpus=["0", "1"],
        clients=httpx.Client(),
    )
    allocate_ports(run)
    first_http = run.ports["http"].copy()
    started = []
    foreign = socket.socket()
    occupied = False
    original_launch = stack_launcher.launch_worker

    def command(run, index):
        nonlocal occupied
        if not occupied:
            foreign.bind(("127.0.0.1", run.ports["http"][index]))
            foreign.listen()
            occupied = True
        return [
            sys.executable,
            str(script),
            str(run.ports["http"][index]),
            str(run.ports["grpc"][index]),
        ]

    def launch(*args, **kwargs):
        try:
            worker = original_launch(*args, **kwargs)
        except process_helpers.WorkerStartupError as error:
            started.append(error.process)
            raise
        started.append(worker.proc)
        return worker

    monkeypatch.setattr(stack_launcher, "engine_command", command)
    monkeypatch.setattr(stack_launcher, "launch_worker", launch)
    try:
        start_workers(run, timeout=30)
        assert set(first_http).isdisjoint(run.ports["http"])
        assert len(run.stack) == 2
        assert all(worker.alive() for worker in run.stack)
        assert any(process.poll() == 1 for process in started)
        for i, worker in enumerate(run.stack):
            assert port_helpers.owns_listener(
                worker.proc, "127.0.0.1", run.ports["http"][i]
            )
    finally:
        cleanup(run)
        foreign.close()
        run.clients.close()
    assert all(process.poll() is not None for process in started)


@pytest.mark.parametrize("router_status", [200, 503])
def test_snapshot_uses_router_metrics_port_and_checks_http_status(
    tmp_path, router_status
):
    requests = []

    def handle(request):
        requests.append(str(request.url))
        if request.url.port == 30001:
            return httpx.Response(router_status, text="router metrics\n")
        return httpx.Response(200, text="worker metrics\n")

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        run = SimpleNamespace(
            case=SimpleNamespace(worker_count=1),
            clients=client,
            ports={"router": 30000, "metrics": 30001, "http": [30002]},
        )
        if router_status == 200:
            snapshot(run, tmp_path)
            assert (tmp_path / "router.prom").read_text(
                encoding="utf-8"
            ) == "router metrics\n"
            assert (tmp_path / "engine0.prom").read_text(
                encoding="utf-8"
            ) == "worker metrics\n"
            assert set(requests) == {
                "http://127.0.0.1:30002/metrics",
                "http://127.0.0.1:30001/metrics",
            }
        else:
            with pytest.raises(httpx.HTTPStatusError):
                snapshot(run, tmp_path)
            assert not (tmp_path / "router.prom").exists()
            assert "http://127.0.0.1:30001/metrics" in requests


@pytest.mark.parametrize("prefill_count", [0, 1], ids=["pd_merge", "pd_disagg"])
@pytest.mark.parametrize("fault", ["engine", "router", "connection", "directory"])
def test_final_snapshot_failure_retains_failed_calibration(
    tmp_path, monkeypatch, prefill_count, fault, capsys
):
    monkeypatch.setattr(case_loader, "PERF_RESULTS_DIR", tmp_path / "published")
    monkeypatch.setenv(case_loader.RUN_SUFFIX_ENV, "snapshot_failure")
    prefix = "pd_disagg" if prefill_count else "pd_merge"
    case = SimpleNamespace(
        worker_count=2,
        prefill_count=prefill_count,
        policy="cache_aware",
        scenario=f"{prefix}_cache_aware",
        concurrency=1,
        task_num=1,
    )
    result = tmp_path / "result"
    result.mkdir()
    row = dict(
        request_id="request-0",
        session_id="session-0",
        status="success",
        ttft_seconds=0.1,
        latency_seconds=0.5,
        output_tokens=3,
        duration_seconds=1.0,
    )
    (result / "requests.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (result / "summary.json").write_text(
        json.dumps(
            {
                "tasks": {
                    "duration_seconds": {
                        "n": 1,
                        "mean": 1.0,
                        "p50": 1.0,
                        "p95": 1.0,
                        "p99": 1.0,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "before").mkdir()
    metrics = (
        "vllm:request_success_total 1\n"
        "vllm:prefix_cache_hits_total 1\n"
        "vllm:prefix_cache_queries_total 2\n"
        'vllm:prompt_tokens_by_source_total{source="local_compute"} 1\n'
    )
    for worker in range(2):
        (tmp_path / "before" / f"engine{worker}.prom").write_text(
            metrics.replace(" 1\n", " 0\n").replace(" 2\n", " 0\n"), encoding="utf-8"
        )
    requests = []

    def handle(request):
        requests.append(str(request.url))
        if request.url.port == 30002 and fault == "connection":
            raise httpx.ConnectError("worker metrics unavailable", request=request)
        bad = (fault == "engine" and request.url.port == 30002) or (
            fault == "router" and request.url.port == 30001
        )
        return httpx.Response(503 if bad else 200, text=metrics)

    if fault == "directory":
        (tmp_path / "after").write_text("not a directory", encoding="utf-8")
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        run = SimpleNamespace(
            case=case,
            out=tmp_path,
            clients=client,
            ports={"router": 30000, "metrics": 30001, "http": [30002, 30003]},
        )
        errors = snapshot(run, tmp_path / "after", strict=False)
        assert len(errors) == 1
        with pytest.raises(SystemExit, match="1"):
            log_summary.write_calibration(
                run,
                replay_validator=lambda result_dir, rows, **kwargs: {"errors": []},
                result_dir=result,
                replay_rc=0,
                wall_seconds=1,
                stalled=False,
                snapshot_errors=errors,
            )
    stats = json.loads((tmp_path / "calibration.json").read_text(encoding="utf-8"))
    assert stats["ok"] is False
    assert stats["requests"] == stats["success"] == 1
    assert stats["snapshot_errors"] == errors
    assert stats["replay_validation"] == {"errors": []}
    assert stats["ttft_s"]["n"] == stats["tpot_ms"]["n"] == 1
    assert "DIAGNOSTIC metrics snapshot failed" in capsys.readouterr().out
    assert not list((tmp_path / "published").rglob("*.json"))
    if fault == "directory":
        assert not requests
    else:
        assert set(requests) == {
            "http://127.0.0.1:30002/metrics",
            "http://127.0.0.1:30003/metrics",
            "http://127.0.0.1:30001/metrics",
        }
        assert (tmp_path / "after/engine1.prom").is_file()
    if fault in {"engine", "connection", "directory"}:
        assert stats["worker_requests"][0] is None
        assert stats["cache_hit_rate"] is None


@pytest.mark.parametrize(
    "scenario,trace_type,endpoint,template",
    [
        (
            "pd_disagg_cache_aware",
            "agentX",
            "/v1/completions",
            "replay_agentX.yaml",
        ),
        (
            "pd_merge_cache_aware",
            "tracelab",
            "/v1/chat/completions",
            "replay_tracelab.yaml",
        ),
    ],
)
def test_replay_uses_the_matching_adapter_template(
    tmp_path, monkeypatch, scenario, trace_type, endpoint, template
):
    package = tmp_path / "agentinfer"
    configs = package / "agentbench/configs"
    configs.mkdir(parents=True)
    for filename in ("replay_agentX.yaml", "replay_tracelab.yaml"):
        (configs / filename).write_text(
            yaml.safe_dump({"experiment": {}, "backend": {}, "replay": {}}),
            encoding="utf-8",
        )
    monkeypatch.setitem(
        sys.modules,
        "agentinfer",
        SimpleNamespace(__file__=str(package / "__init__.py")),
    )
    vllm_package = tmp_path / "vllm"
    vllm_package.mkdir()
    (vllm_package / "vllm-rs").touch()
    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(__file__=str(vllm_package / "__init__.py"))
    )
    case = case_loader.load_router_policy_case(SUITE / "cases" / f"{scenario}.json")
    assert case.replay_config.name == template
    run = SimpleNamespace(
        case=case,
        out=tmp_path,
        ports={"router": 30000, "metrics": 30001, "http": [30002]},
    )
    config = yaml.safe_load(runtime_config(run).read_text(encoding="utf-8"))
    assert config["replay"]["trace_type"] == trace_type
    assert config["backend"]["endpoint"] == endpoint
    assert config["replay"]["trace_same_agent_gap_scale"] == case.gap_scale
    if scenario.startswith("pd_disagg_"):
        assert case.prefill_count == 2
        assert case.trace_sha256
        assert case.task_waves
        assert config["replay"]["sample_seed"] == 4773
        assert config["experiment"]["task_num"] == 16
        assert config["experiment"]["max_concurrency"] == 8
        assert config["replay"]["max_inflight_requests"] == 2
    else:
        assert not case.task_waves
        assert config["replay"]["sample_seed"] == 0
        assert config["replay"]["max_inflight_requests"] == 1
