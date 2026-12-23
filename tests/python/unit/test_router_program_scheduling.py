"""Check the L4 Program replay fixtures, command parity and comparison on CPU."""

import json
import runpy
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.python.e2e.perf.router_policy import (
    case_loader,
    stack_launcher,
    test_program_scheduling as program,
)
from tests.python.e2e.perf.router_policy.data import extract_agentx_program as data

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


def test_serial_agentx_slice(tmp_path):
    path = case_loader.prepare_trace(
        program.CASES.parent / "data" / data.TRACE_FILE,
        out_dir=tmp_path,
        trace_type="agentX",
        expected_sha256=data.TRACE_SHA256,
    )
    sessions = [json.loads(line) for line in path.read_text().splitlines()]
    assert [s["id"] for s in sessions] == list(data.WINDOWS)
    assert len(sessions) == 16
    calls = []
    for session in sessions:
        (group,) = session["requests"]
        assert group["type"] == "subagent"
        chain = group["requests"]
        assert len(chain) == 8
        for left, right in zip(chain, chain[1:]):
            assert right["hash_ids"][: len(left["hash_ids"])] == left["hash_ids"]
            assert right["in"] > left["in"]
            assert 0 <= right["t"] - left["t"] - left["api_time"] <= 2
        calls.extend(chain)
    assert sum(q["in"] for q in calls) == 4_331_584
    assert sum(q["out"] for q in calls) == 15_422
    assert max(q["in"] + q["out"] for q in calls) <= 40960


@pytest.mark.parametrize("layout,prefills", [("pd_merge", 0), ("pd_disagg", 2)])
def test_program_and_baseline_share_http_stack(layout, prefills, monkeypatch, tmp_path):
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.setattr(case_loader, "packaged_replay_agentx_yaml", lambda _: tmp_path)
    case = case_loader.load_router_policy_case(program.CASES / f"{layout}.json")
    assert case.model == "Qwen/Qwen3-4B-Instruct-2507"
    assert case.trace_sha256 == data.TRACE_SHA256
    assert case.task_num == 16 and case.max_inflight == 1
    assert case.task_waves and case.gap_scale == 0.01 and case.sample_seed == 4773
    assert case.kv_retention_ttl_seconds == 0.5
    assert case.worker_count == 4 and case.prefill_count == prefills
    assert case.concurrency == (8 if prefills else 16)
    # Ordinary CLI flags need no launcher code on either side.
    case = replace(
        case,
        router={**case.router, "eviction_interval": 42, "disable_retries": True},
        per_worker={**case.per_worker, "seed": 0},
    )
    ports = dict(http=[8100, 8101, 8102, 8103], router=8080, metrics=9090)
    run = SimpleNamespace(case=case, ports=ports)
    for i in range(4):
        cmd = stack_launcher.engine_command(run, i)
        assert cmd[:2] == ["vllm", "serve"]
        assert "--enable-prefix-caching" in cmd
        assert "--enforce-eager" in cmd
        assert cmd[cmd.index("--seed") + 1] == "0"
        assert cmd[cmd.index("--kv-cache-memory-bytes") + 1] == str(12 * 1024**3)
        assert "--kv-events-config" not in cmd
        if prefills:
            transfer = json.loads(cmd[cmd.index("--kv-transfer-config") + 1])
            assert transfer == {
                "kv_connector": "NixlConnector",
                "kv_role": "kv_producer" if i < prefills else "kv_consumer",
            }
        else:
            assert "--kv-transfer-config" not in cmd

    run.case = program.arm_case(case, "program_scheduling")
    enabled = stack_launcher.router_command(run)
    run.case = program.arm_case(case, "cache_aware")
    baseline = stack_launcher.router_command(run)
    assert baseline[baseline.index("--policy") + 1] == "cache_aware"
    assert "--protocol" not in baseline and "--disable-retries" in baseline
    assert baseline[baseline.index("--eviction-interval") + 1] == "42"
    assert baseline.count("--prefill") == baseline.count("--decode") == prefills
    for port in ports["http"]:
        assert f"http://127.0.0.1:{port}" in baseline
    index = enabled.index("--enable-program-scheduling")
    assert enabled[index + 1] == "--program-scheduling-config-json"
    assert (
        json.loads(enabled[index + 2]) == case.router["program_scheduling_config_json"]
    )
    assert enabled[:index] + enabled[index + 3 :] == baseline


@pytest.mark.parametrize("field", ["prefill", "worker_urls", "prometheus_port", "port"])
def test_router_params_cannot_replace_dynamic_endpoints(field, tmp_path):
    config = case_loader.load_case(program.CASES / "pd_merge.json")
    config["router_params"][field] = "invalid"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=f"reserved router_params.{field}"):
        case_loader.load_router_policy_case(path)


def test_http_workers_skip_grpc_setup_and_use_distinct_nixl_ports(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(case_loader, "packaged_replay_agentx_yaml", lambda _: tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    case = case_loader.load_router_policy_case(program.CASES / "pd_disagg.json")
    launch = Mock()
    monkeypatch.setattr(stack_launcher, "launch_worker", launch)
    monkeypatch.setattr(stack_launcher, "wait_workers_ready", Mock())
    run = stack_launcher.open_cell(case, out_dir=tmp_path)
    try:
        stack_launcher.allocate_ports(run)
        assert set(run.ports) == {"http", "router", "metrics", "nixl_side"}
        stack_launcher.start_workers(run)
        stack_launcher._require_resolved_kv_events(run)
        envs = [call.kwargs["env"] for call in launch.call_args_list]
        assert [env["CUDA_VISIBLE_DEVICES"] for env in envs] == run.gpus
        assert all(env["VLLM_USE_RUST_FRONTEND"] == "0" for env in envs)
        assert len({env["VLLM_NIXL_SIDE_CHANNEL_PORT"] for env in envs}) == 4
        assert all(holder is None for holder in run.port_holders[:-2])
        assert [holder.getsockname()[1] for holder in run.port_holders[-2:]] == [
            run.ports["router"],
            run.ports["metrics"],
        ]
    finally:
        stack_launcher.cleanup(run)
        run.clients.close()


@pytest.mark.parametrize("arm", ["cache_aware", "program_scheduling", None])
def test_replay_retention_hints_are_paired_and_clear_on_last_turn(
    arm, tmp_path, monkeypatch
):
    class Transport:
        validate_tracelab_context = None

        def _body(self, task, node, prompt):
            return {"vllm_xargs": {"agentic_context": '{"program_id":"one"}'}}

    for module, value in (
        (
            "agentinfer.agentbench.replay.executor",
            SimpleNamespace(ReplayExecutor=object),
        ),
        (
            "agentinfer.agentbench.replay.transport",
            SimpleNamespace(ReplayTransport=Transport),
        ),
        (
            "agentinfer.agentcache.entrypoints.cli.main",
            SimpleNamespace(main=lambda args: 0),
        ),
    ):
        monkeypatch.setitem(sys.modules, module, value)
    case = SimpleNamespace(program_arm=arm, kv_retention_ttl_seconds=0.75)
    run = SimpleNamespace(case=case, out=tmp_path, env={})
    entry = stack_launcher._write_replay_entry(run)
    monkeypatch.setenv("AGENTX_TASK_WAVES", "0")
    monkeypatch.setenv("AGENTX_TASK_STAGGER", "0")
    monkeypatch.setenv("AGENTX_RETENTION_SECONDS", run.env["AGENTX_RETENTION_SECONDS"])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(entry))
    assert result.value.code == 0
    nodes = [SimpleNamespace(runtime_request_id=i) for i in range(8)]
    task = SimpleNamespace(requests=nodes)
    for node in nodes:
        body = Transport()._body(task, node, None)
        expected = {"program_id": "one"}
        if arm:
            more = node != nodes[-1]
            expected.update(
                expected_resume=more, kv_retention_ttl_seconds=0.75 if more else 0.0
            )
        assert json.loads(body["vllm_xargs"]["agentic_context"]) == expected


def test_compare_requires_the_same_work_and_includes_queueing():
    latency = dict(mean=10, p50=9, p95=18)
    before = dict(
        requests=128,
        success=128,
        input_tokens=4_331_584,
        output_tokens=15_422,
        concurrency=8,
        makespan_seconds=60,
        replay_validation={
            "source_order": ["a", "b"],
            "workload_fingerprint": "matched",
        },
        jct_s=latency,
        ttft_s=latency,
    )
    after = {**before, "makespan_seconds": 48, "jct_s": {**latency, "mean": 9}}
    result = program.compare(before, after)
    assert result["jct_s.mean"] == pytest.approx(10)
    assert result["makespan_seconds"] == pytest.approx(20)
    for field in ("input_tokens", "output_tokens", "success", "concurrency"):
        with pytest.raises(ValueError, match=field):
            program.compare(before, {**after, field: 0})
    with pytest.raises(ValueError, match="order"):
        program.compare(
            before, {**after, "replay_validation": {"source_order": ["b", "a"]}}
        )
    with pytest.raises(ValueError, match="fingerprint"):
        program.compare(
            before,
            {
                **after,
                "replay_validation": {
                    **after["replay_validation"],
                    "workload_fingerprint": "other",
                },
            },
        )
    with pytest.raises(ValueError, match="measurement"):
        program.compare(before, {**after, "makespan_seconds": float("nan")})


def test_agentx_replay_rejects_partial_tasks_and_changed_turns(monkeypatch, tmp_path):
    # The common validator checks IDs against the source analysis. Exercise
    # the additional serial-window contract with a single actor here.
    monkeypatch.setattr(program, "validate_replay", lambda *a, **kw: {"errors": []})
    calls = [
        {
            "runtime_request_id": str(i),
            "source_key": str(i),
            "actor_id": "one",
            "planned_input_tokens": 1024 + i,
            "planned_output_tokens": 10,
            "send_after": str(i - 1) if i else None,
        }
        for i in range(data.TURNS)
    ]
    rows = [
        {"request_id": str(i), "input_tokens": 1024 + i, "output_tokens": 10}
        for i in range(data.TURNS)
    ]
    task = {"requests": calls, "source_session_id": "example"}
    plan = {"tasks": [task], "workload_fingerprint": "hash"}

    def errors(completed=1):
        (tmp_path / "replay-plan.json").write_text(json.dumps(plan))
        (tmp_path / "summary.json").write_text(
            json.dumps({"tasks": {"completed": completed, "failed": 1 - completed}})
        )
        return program.validate_program_replay(tmp_path, rows, task_num=1)["errors"]

    assert not errors()
    assert errors(completed=0)
    rows[-1]["output_tokens"] -= 1
    assert errors()
    rows[-1]["output_tokens"] += 1
    calls[-1]["send_after"] = None
    assert errors()


@pytest.mark.parametrize(
    "jct,makespan,passes", [(95, 95, True), (100, 80, False), (80, 96, False)]
)
def test_only_passing_pairs_are_published(jct, makespan, passes, monkeypatch, tmp_path):
    monkeypatch.setattr(program, "version", lambda _: "0.30.0")
    monkeypatch.setattr(case_loader, "PERF_RUN_DIR", tmp_path)
    monkeypatch.setattr(case_loader, "packaged_replay_agentx_yaml", lambda _: tmp_path)
    results = tmp_path / "published"
    monkeypatch.setattr(case_loader, "PERF_RESULTS_DIR", results)
    monkeypatch.setenv("AGENTX_RUN_SUFFIX", "test")

    def replay(case, *, out_dir, replay_validator):
        baseline = case.program_arm == "cache_aware"
        assert replay_validator is program.validate_program_replay
        stats = dict(
            ok=True,
            scenario=case.scenario,
            router_policy=case.program_arm,
            requests=128,
            success=128,
            input_tokens=100,
            output_tokens=20,
            concurrency=case.concurrency,
            task_num=case.task_num,
            makespan_seconds=100 if baseline else makespan,
            jct_s=dict(mean=100 if baseline else jct, p50=100, p95=100),
            ttft_s=dict(mean=1, p50=1, p95=1),
            replay_validation=dict(source_order=["one"], workload_fingerprint="hash"),
        )
        out_dir.mkdir()
        (out_dir / "calibration.json").write_text(json.dumps(stats))
        return out_dir

    monkeypatch.setattr(program, "run_router_policy_cell", replay)
    if passes:
        program.test_agentx_program_scheduling("pd_merge")
        for arm in ("cache_aware", "program_scheduling"):
            path = results / f"pd_merge_agentx_{arm}_test" / "c16_t16.json"
            assert json.loads(path.read_text())["router_policy"] == arm
    else:
        with pytest.raises(AssertionError):
            program.test_agentx_program_scheduling("pd_merge")
        assert not results.exists()
    assert len(list(tmp_path.rglob("reduction_pct.json"))) == 1
