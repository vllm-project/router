"""CPU checks for the comparison's pinned workload and replay integrity."""

import json
from copy import deepcopy
from dataclasses import replace

import pytest

from tests.python.e2e.perf.router_policy import case_loader
from tests.python.e2e.perf.router_policy import (
    test_router_policy_scenarios as scenarios,
)
from tests.python.e2e.perf.router_policy.comparison import runner
from tests.python.e2e.perf.router_policy.comparison.gateways import (
    dynamo_policy,
    dynamo_workers_ready,
    smg_router_command,
)
from tests.python.e2e.perf.router_policy.comparison.measurements import (
    METRICS,
    compare,
    metric_delta,
)
from tests.python.e2e.perf.router_policy.comparison.replay_hooks import (
    DynamoReplayClient,
)
from tests.python.e2e.perf.router_policy.comparison.runner import KV_BYTES
from tests.python.e2e.perf.router_policy.conftest import (
    CASES_DIR as CASES,
)
from tests.python.e2e.perf.router_policy.conftest import (
    _scenario_cells,
)
from tests.python.e2e.perf.router_policy.stack_launcher import (
    allocate_ports,
    cleanup,
    engine_command,
    open_cell,
)

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def stub_engine_binary(monkeypatch):
    monkeypatch.setattr(case_loader, "_vllm_rs_bin", lambda: "vllm-rs")


def test_dynamo_replay_preserves_token_ids_and_native_hints():
    body = {
        "prompt": [1, 2, 3],
        "max_tokens": 4,
        "min_tokens": 4,
        "ignore_eos": True,
        "add_special_tokens": False,
        "vllm_xargs": {"agentic_context": "{}"},
        "nvext": {"agent_hints": {"osl": 4}},
    }
    original = deepcopy(body)
    assert DynamoReplayClient.body(body) == {
        key: value
        for key, value in original.items()
        if key not in ("vllm_xargs", "add_special_tokens")
    }
    assert body == original


@pytest.mark.parametrize("layout,prefill", [("pd_merge", 0), ("pd_disagg", 2)])
def test_comparison_all_gateways_use_pinned_deployment(
    tmp_path, monkeypatch, layout, prefill
):
    monkeypatch.setattr(
        case_loader, "packaged_replay_agentx_yaml", lambda _: tmp_path / "replay.yaml"
    )
    case = case_loader.load_router_policy_case(CASES / f"{layout}_gateways.json")
    assert case.concurrency == 8
    assert case.task_num == 16 and case.task_waves
    assert case.trace_type == "agentX"
    assert case.worker_count == 4
    assert case.prefill_count == prefill
    assert case.per_worker["kv_cache_memory_bytes"] == KV_BYTES
    assert (
        case_loader.prepare_trace(
            case.trace_path,
            out_dir=tmp_path,
            trace_type=case.trace_type,
            expected_sha256=case.trace_sha256,
        )
        == case.trace_path
    )
    ports = {
        "router": 30001,
        "metrics": 30002,
        "http": list(range(31000, 31004)),
        "grpc": list(range(32000, 32004)),
        "kv_pub": list(range(33000, 33004)),
        "kv_replay": list(range(34000, 34004)),
        "handshake": list(range(35000, 35004)),
    }
    for gateway in ("smg", "dynamo"):
        config = {**case.router, "gateway": gateway}
        arm = replace(case, router=config, vllm_rs="vllm-rs")
        run = open_cell(arm, out_dir=tmp_path / gateway)
        run.ports = ports
        try:
            cmd = engine_command(run, 0)
            for flag, expected in (
                ("--kv-cache-memory-bytes", str(KV_BYTES)),
                ("--max-model-len", str(case.per_worker["max_model_len"])),
                ("--block-size", "16"),
                ("--tensor-parallel-size", "1"),
            ):
                assert cmd[cmd.index(flag) + 1] == expected
            assert "--enforce-eager" in cmd
            events = json.loads(cmd[cmd.index("--kv-events-config") + 1])
            assert events["endpoint"] == f"tcp://*:{ports['kv_pub'][0]}"
            assert ("--kv-transfer-config" in cmd) == bool(prefill)
            if gateway == "smg":
                argv = smg_router_command(run)
                assert "--priority-scheduler-enabled" in argv
                assert "--routing-key-override" in argv
                assert argv[argv.index("--policy") + 1] == "cache_aware"
            else:
                config = dynamo_policy(bool(prefill))
                assert config["request_classifier"]["type"] == "thunderagent"
                assert config["router"]["use_kv_events"]
                assert config["worker_selection"][
                    "decode" if prefill else "aggregated"
                ] == ("thunderagent" if prefill else "default")
        finally:
            run.clients.close()


@pytest.mark.parametrize("layout,prefill", [("pd_merge", 0), ("pd_disagg", 2)])
def test_dynamo_readiness_counts_generation_instances(
    tmp_path, monkeypatch, layout, prefill
):
    monkeypatch.setattr(
        case_loader, "packaged_replay_agentx_yaml", lambda _: tmp_path / "replay.yaml"
    )
    case = case_loader.load_router_policy_case(CASES / f"{layout}_gateways.json")
    case = replace(case, served_model_name="/local/model/Qwen3-4B")
    run = open_cell(case, out_dir=tmp_path)
    models = {
        "data": [
            {
                "id": case.served_model_name,
                "context_window": case.per_worker["max_model_len"],
            }
        ]
    }
    instances = [
        {
            "namespace": "router-policy-ci",
            "component": "prefill" if i < prefill else "backend",
            "endpoint": endpoint,
            "instance_id": i,
        }
        for i in range(4)
        for endpoint in ("generate", "worker_kv_query_source")
    ]
    try:
        assert dynamo_workers_ready(run, models, {"instances": instances})
        assert not dynamo_workers_ready(run, models, {"instances": instances[2:]})
        models["data"][0]["context_window"] = 1024
        assert not dynamo_workers_ready(run, models, {"instances": instances})
    finally:
        run.clients.close()


def stats():
    result = dict(
        requests=28,
        success=28,
        input_tokens=100,
        output_tokens=50,
        task_num=8,
        concurrency=8,
        engine_capacities=[87376] * 4,
        gpu_memory_limit_mib=23034,
        kv_cache_memory_bytes=KV_BYTES,
        replay_validation={
            "workload_fingerprint": "same",
            "prompt_hashes": [["s", "r", "hash"]],
            "completed_tasks": 8,
        },
    )
    for metric in METRICS:
        name, _, field = metric.partition(".")
        if field:
            result.setdefault(name, {})[field] = 100
        else:
            result[name] = 100
    return result


def test_directional_gains_and_identical_workload():
    baseline = stats()
    smg = deepcopy(baseline)
    smg["jct_s"]["mean"] = 80
    smg["throughput_tok_s"] = 125
    gain = compare(smg, baseline)
    assert gain["jct_s.mean"] == pytest.approx(20)
    assert gain["throughput_tok_s"] == pytest.approx(25)
    smg["replay_validation"]["prompt_hashes"][0][-1] = "different"
    with pytest.raises(ValueError, match="prompt_hashes"):
        compare(smg, baseline)


def test_counter_requires_final_measurement(tmp_path):
    for stage in ("before", "after"):
        (tmp_path / stage).mkdir()
    (tmp_path / "before/router.prom").write_text('count{source="header"} 1\n')
    (tmp_path / "after/router.prom").write_text('count{source="header"} 4\n')
    assert metric_delta(tmp_path, "count", {"source": "header"}) == 3
    with pytest.raises(ValueError, match="missing"):
        metric_delta(tmp_path, "count", {"source": "other"})


def test_smg_native_transport_preserves_token_ids_and_usage():
    import asyncio

    import httpx

    from tests.python.e2e.perf.router_policy.comparison.smg_transport import (
        SMGReplayClient,
    )

    original = {
        "model": "Qwen3",
        "prompt": [101, 102],
        "max_tokens": 2,
        "min_tokens": 2,
        "ignore_eos": True,
        "seed": 4773,
    }

    async def handle(request):
        assert request.url.path == "/generate"
        body = json.loads(request.content)
        assert body["input_ids"] == original["prompt"]
        assert body["sampling_params"] == {
            "max_new_tokens": 2,
            "min_new_tokens": 2,
            "ignore_eos": True,
            "sampling_seed": 4773,
        }
        meta = {"prompt_tokens": 2, "completion_tokens": 2, "finish_reason": "length"}
        if not body["stream"]:
            return httpx.Response(200, json={"text": "ab", "meta_info": meta})
        chunks = [
            {
                "text": "a",
                "meta_info": {
                    "prompt_tokens": 2,
                    "completion_tokens": 1,
                    "finish_reason": None,
                },
            },
            {
                "text": "ab",
                "meta_info": {
                    "prompt_tokens": 2,
                    "completion_tokens": 2,
                    "finish_reason": None,
                },
            },
            {"text": "ab", "meta_info": meta},
        ]
        data = "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks)
        return httpx.Response(200, text=data + "data: [DONE]\n\n")

    async def exercise():
        client = SMGReplayClient(
            httpx.AsyncClient(transport=httpx.MockTransport(handle))
        )
        try:
            response = await client.post(
                "http://smg/v1/completions", json=original, headers={}
            )
            assert response.json()["usage"] == {
                "prompt_tokens": 2,
                "completion_tokens": 2,
            }
            async with client.stream(
                "POST",
                "http://smg/v1/completions",
                json={**original, "stream": True},
                headers={},
            ) as response:
                lines = [line async for line in response.aiter_lines()]
            assert lines[-1] == "data: [DONE]"
            chunks = [json.loads(line[6:]) for line in lines[:-1]]
            assert "".join(chunk["choices"][0]["text"] for chunk in chunks) == "ab"
            assert chunks[-1]["usage"] == {"prompt_tokens": 2, "completion_tokens": 2}
        finally:
            await client.aclose()

    asyncio.run(exercise())


def test_dynamo_system_ports_fit_native_i16(tmp_path, monkeypatch):
    monkeypatch.setattr(
        case_loader, "packaged_replay_agentx_yaml", lambda _: tmp_path / "replay.yaml"
    )
    case = case_loader.load_router_policy_case(CASES / "pd_merge_gateways.json")
    case = replace(case, router={**case.router, "gateway": "dynamo"})
    run = open_cell(case, out_dir=tmp_path)
    try:
        allocate_ports(run)
        system_ports = [run.ports["metrics"], *run.ports["sidecar"]]
        assert all(0 < port <= 32767 for port in system_ports)
        assert len(set(system_ports)) == 5
        assert run.ports["router_metrics"] == run.ports["router"]
    finally:
        cleanup(run)
        run.clients.close()


def test_gateway_selection_is_opt_in():
    ordinary = set(_scenario_cells())
    comparisons = set(_scenario_cells(comparison=True))
    assert comparisons == {
        (CASES / f"pd_{layout}_gateways.json", 8) for layout in ("merge", "disagg")
    }
    assert ordinary and not ordinary.intersection(comparisons)


@pytest.mark.parametrize("layout", ["pd_merge", "pd_disagg"])
@pytest.mark.parametrize("fail_first", [False, True])
def test_shared_cell_prepares_one_trace_and_publishes_only_a_pair(
    tmp_path, monkeypatch, layout, fail_first
):
    path = CASES / f"{layout}_gateways.json"
    config = case_loader.load_case(path)
    reference = case_loader.load_case(CASES / f"{layout}_cache_aware.json")
    assert "baseline_metrics" not in config and "retry" not in config
    assert "router_params" not in config
    assert config["runtime"]["model"] == reference["runtime"]["model"]
    assert config["workers"]["count"] == reference["workers"]["count"]
    if layout == "pd_disagg":
        assert config["runtime"] == reference["runtime"]
        assert config["benchmark_params"] == reference["benchmark_params"]

    monkeypatch.setattr(case_loader, "PERF_RUN_DIR", tmp_path / "run")
    monkeypatch.setattr(case_loader, "PERF_RESULTS_DIR", tmp_path / "published")
    monkeypatch.setattr(
        case_loader, "packaged_replay_agentx_yaml", lambda _: tmp_path / "dummy.yaml"
    )
    monkeypatch.setattr(runner, "gpu_info", lambda: ([], [], 0.95))
    monkeypatch.setattr(runner, "gateway_versions", lambda: {"smg": "1.14.0"})
    seen = []

    def measure(case, gateway, out, command, devices, validator):
        out.mkdir()
        seen.append((gateway, case.trace_path))
        assert case.trace_path.is_file()
        assert validator.func is scenarios.validate_replay
        assert validator.keywords["audit_prompts"]
        expected = 34 if layout == "pd_disagg" else 64
        assert validator.keywords["expected_inventory"] == (16, expected)
        if fail_first and len(seen) == 1:
            raise RuntimeError("worker failed")
        return dict(
            stats(), ok=True, scenario=f"{layout}_{gateway}", router_policy=gateway
        )

    monkeypatch.setattr(runner, "run_arm", measure)
    if fail_first:
        with pytest.raises(RuntimeError, match="worker failed"):
            scenarios._run_cell(path, 8)
    else:
        result = scenarios._run_cell(path, 8)
        assert (result / "comparison.json").is_file()
    assert [gateway for gateway, _ in seen] == config["gateways"]
    assert len({trace for _, trace in seen}) == 1
    assert len(list((tmp_path / "published").rglob("*.json"))) == (
        0 if fail_first else 2
    )
