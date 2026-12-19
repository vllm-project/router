"""CPU checks for router policy workers and the pinned replay configuration."""

import io
import json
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

pytestmark = [pytest.mark.ready, pytest.mark.cpu]
SUITE = Path(__file__).parents[1] / "e2e/perf/router_policy"


def test_nightly_selects_http_merged_case_without_standalone_grpc_job():
    pipeline = yaml.safe_load(
        (SUITE.parents[4] / ".buildkite/test-nightly.yml").read_text(encoding="utf-8")
    )
    steps = {
        step["key"]: step
        for group in pipeline["steps"]
        for step in group.get("steps", [])
        if "key" in step
    }
    assert "grpc-perf-e2e" not in steps
    assert "pd_merge and c8" in steps["router-policy-perf-e2e"]["command"]
    from tests.python.e2e.perf.router_policy.conftest import _scenario_cells

    selected = {
        (path.stem, level)
        for path, level in _scenario_cells()
        if path.stem.startswith("pd_merge") and level == 8
    }
    assert selected == {
        ("pd_merge_cache_aware", 8),
        ("pd_merge_cache_aware_http", 8),
        ("pd_merge_kv_aware", 8),
        ("pd_merge_kv_aware_affinity", 8),
    }


@pytest.fixture(
    params=(
        "pd_merge_cache_aware",
        "pd_merge_kv_aware",
        "pd_merge_kv_aware_affinity",
        "pd_disagg_cache_aware",
        "pd_disagg_kv_aware",
    )
)
def worker_case(request, monkeypatch, tmp_path):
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
    return case_loader.load_router_policy_case(
        SUITE / "cases" / f"{request.param}.json"
    )


@pytest.fixture
def http_case(monkeypatch, tmp_path):
    monkeypatch.setattr(
        case_loader, "_vllm_rs_bin", lambda: pytest.fail("HTTP worker required vllm-rs")
    )
    monkeypatch.setattr(
        case_loader, "packaged_replay_agentx_yaml", lambda _: tmp_path / "replay.yaml"
    )
    return case_loader.load_router_policy_case(
        SUITE / "cases/pd_merge_cache_aware_http.json"
    )


def test_http_case_preserves_the_merged_trace_workload(http_case):
    source = json.loads(
        (SUITE / "cases/pd_merge_cache_aware.json").read_text(encoding="utf-8")
    )
    target = json.loads(http_case.path.read_text(encoding="utf-8"))
    assert target.pop("id") == "pd_merge_cache_aware_http"
    source.pop("id")
    assert target["workers"].pop("protocol") == "http"
    assert source["workers"].pop("protocol") == "grpc"
    assert target["router_params"].pop("protocol") == "http"
    source["router_params"].pop("protocol")
    assert target == source
    assert http_case.vllm_rs == ""


def test_http_worker_commands_and_router_use_http(http_case):
    ports = {
        name: [base + i for i in range(4)]
        for name, base in (("http", 31000), ("kv_pub", 33000), ("kv_replay", 34000))
    }
    ports.update(router=30000, metrics=30001)
    run = SimpleNamespace(case=http_case, ports=ports)
    for worker in range(4):
        argv = engine_command(run, worker)
        assert argv[:3] == ["vllm", "serve", http_case.model]
        assert argv[argv.index("--port") + 1] == str(ports["http"][worker])
        assert (
            argv[argv.index("--served-model-name") + 1] == http_case.served_model_name
        )
        assert "--enable-prefix-caching" in argv
        assert argv[argv.index("--kv-cache-memory-bytes") + 1] == str(12 * 1024**3)
        assert "--grpc-port" not in argv
        assert "--handshake-port" not in argv
        assert "--" not in argv
    command = stack_launcher.router_command(run)
    index = command.index("--worker-urls")
    assert command[index + 1 : index + 5] == [
        f"http://127.0.0.1:{port}" for port in ports["http"]
    ]
    assert command[command.index("--policy") + 1] == "cache_aware"
    assert "--vllm-pd-disaggregation" not in command


def test_http_startup_pins_python_frontend_and_skips_control_rpc(
    http_case, monkeypatch, tmp_path
):
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    started = []

    def worker(command, **options):
        started.append((command, options))
        return SimpleNamespace(proc=Mock(), label=options["label"], stop=Mock())

    monkeypatch.setattr(stack_launcher, "launch_worker", worker)
    health = Mock()
    monkeypatch.setattr(stack_launcher, "wait_workers_ready", health)
    control = Mock(side_effect=AssertionError("HTTP cache_aware queried gRPC control"))
    monkeypatch.setattr(stack_launcher, "_grpc_kv_endpoints", control)
    run = open_cell(http_case, out_dir=tmp_path)
    try:
        allocate_ports(run)
        start_workers(run)
        stack_launcher._require_resolved_kv_events(run)
        assert len(started) == 4
        assert [options["env"]["CUDA_VISIBLE_DEVICES"] for _, options in started] == [
            "0",
            "1",
            "2",
            "3",
        ]
        assert all(
            options["env"]["VLLM_USE_RUST_FRONTEND"] == "0" for _, options in started
        )
        health.assert_called_once()
        control.assert_not_called()
    finally:
        cleanup(run)
        run.clients.close()


@pytest.mark.parametrize(
    "worker_protocol,router_protocol,policy,prefill_count",
    [
        ("http", "grpc", "cache_aware", 0),
        ("ftp", "ftp", "cache_aware", 0),
        ("http", "http", "kv_aware", 0),
        ("http", "http", "cache_aware", 2),
    ],
)
def test_http_replay_rejects_unsupported_combinations(
    tmp_path, worker_protocol, router_protocol, policy, prefill_count
):
    raw = json.loads(
        (SUITE / "cases/pd_merge_cache_aware_http.json").read_text(encoding="utf-8")
    )
    raw["workers"].update(protocol=worker_protocol, prefill_count=prefill_count)
    raw["router_params"].update(protocol=router_protocol, policy=policy)
    path = tmp_path / "case.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="protocols must match|HTTP replay currently"):
        case_loader.load_router_policy_case(path)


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
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    run = open_cell(worker_case, out_dir=tmp_path)
    allocate_ports(run)
    try:
        yield run, processes, health_checks
    finally:
        cleanup(run)
        run.clients.close()


def test_worker_startup_launches_all_gpus_before_waiting(worker_startup, monkeypatch):
    run, processes, health_checks = worker_startup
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
        router={"protocol": "grpc"},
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
