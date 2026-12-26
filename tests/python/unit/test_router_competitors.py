"""CPU checks for the competitor workloads and replay integrity."""

import json
from copy import deepcopy
from dataclasses import replace

import pytest
import yaml

from tests.python.e2e.perf.router_policy import case_loader
from tests.python.e2e.perf.router_policy import (
    test_router_policy_scenarios as scenarios,
)
from tests.python.e2e.perf.router_policy.competitors.launch import (
    dynamo_policy,
    dynamo_workers_ready,
    smg_router_command,
)
from tests.python.e2e.perf.router_policy.competitors.replay import (
    DynamoReplayClient,
)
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
    runtime_config,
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
def test_competitors_use_shared_deployment(tmp_path, monkeypatch, layout, prefill):
    monkeypatch.setattr(
        case_loader, "packaged_replay_agentx_yaml", lambda _: tmp_path / "replay.yaml"
    )
    case = case_loader.load_router_policy_case(
        CASES / f"{layout}_competitors.json", competitor="dynamo"
    )
    assert case.concurrency == 8
    assert case.task_num == 16 and case.task_waves
    assert case.trace_type == "agentX"
    assert case.worker_count == 4
    assert case.prefill_count == prefill
    assert case.per_worker["kv_cache_memory_bytes"] == 12 * 1024**3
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
    case.replay_config.write_text(
        yaml.safe_dump({"experiment": {}, "backend": {}, "replay": {}})
    )
    workloads = []
    for competitor in ("smg", "dynamo"):
        arm = case_loader.load_router_policy_case(
            CASES / f"{layout}_competitors.json", competitor=competitor
        )
        assert arm.per_worker == case.per_worker
        assert arm.scenario == f"{layout}_agentx_{competitor}"
        run = open_cell(arm, out_dir=tmp_path / competitor)
        run.ports = ports
        try:
            bench = yaml.safe_load(runtime_config(run).read_text())
            workloads.append(
                (bench["experiment"], bench["replay"], bench["backend"]["endpoint"])
            )
            cmd = engine_command(run, 0)
            for flag, expected in (
                ("--kv-cache-memory-bytes", str(12 * 1024**3)),
                ("--max-model-len", str(case.per_worker["max_model_len"])),
                ("--tensor-parallel-size", "1"),
            ):
                assert cmd[cmd.index(flag) + 1] == expected
            assert ("--enforce-eager" in cmd) == (not prefill)
            events = json.loads(cmd[cmd.index("--kv-events-config") + 1])
            assert events["endpoint"] == f"tcp://*:{ports['kv_pub'][0]}"
            assert ("--kv-transfer-config" in cmd) == bool(prefill)
            if competitor == "smg":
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
    assert workloads[0] == workloads[1]


@pytest.mark.parametrize("layout,prefill", [("pd_merge", 0), ("pd_disagg", 2)])
def test_dynamo_readiness_counts_generation_instances(
    tmp_path, monkeypatch, layout, prefill
):
    monkeypatch.setattr(
        case_loader, "packaged_replay_agentx_yaml", lambda _: tmp_path / "replay.yaml"
    )
    case = case_loader.load_router_policy_case(
        CASES / f"{layout}_competitors.json", competitor="dynamo"
    )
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


def test_smg_native_transport_preserves_token_ids_and_usage():
    import asyncio

    import httpx

    from tests.python.e2e.perf.router_policy.competitors.smg_transport import (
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
    case = case_loader.load_router_policy_case(
        CASES / "pd_merge_competitors.json", competitor="dynamo"
    )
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


def test_competitor_selection_is_opt_in():
    ordinary = set(_scenario_cells())
    for competitor in ("smg", "dynamo"):
        selected = set(_scenario_cells(competitor))
        assert selected == {
            (CASES / f"pd_{layout}_competitors.json", 8)
            for layout in ("merge", "disagg")
        }
        assert ordinary and not ordinary.intersection(selected)


@pytest.mark.parametrize("layout", ["pd_merge", "pd_disagg"])
def test_competitor_cases_share_workload_and_run_independently(
    tmp_path, monkeypatch, layout
):
    path = CASES / f"{layout}_competitors.json"
    config = case_loader.load_case(path)
    reference = case_loader.load_case(CASES / f"{layout}_cache_aware.json")
    assert "baseline_metrics" not in config and "retry" not in config
    if layout == "pd_disagg":
        for section in ("workers", "runtime", "benchmark_params"):
            assert config[section] == reference[section]
    monkeypatch.setattr(case_loader, "PERF_RUN_DIR", tmp_path)
    monkeypatch.setattr(
        case_loader, "packaged_replay_agentx_yaml", lambda _: tmp_path / "replay.yaml"
    )
    monkeypatch.setenv("AGENTX_RUN_SUFFIX", "fixed")
    seen = []

    def measure(case, *, replay_validator, out_dir, run_suffix, baseline):
        assert replay_validator.func is scenarios.validate_replay
        assert replay_validator.keywords["expected_inventory"] == (
            16,
            34 if layout == "pd_disagg" else 64,
        )
        assert replay_validator.keywords["validate_usage"]
        assert case.scenario in out_dir.parent.name
        if case.router["competitor"] == "dynamo":
            (out_dir / "dynamo-discovery").mkdir(parents=True)
        assert case.trace_path.is_file()
        seen.append(case)
        return out_dir

    monkeypatch.setattr(scenarios, "run_router_policy_cell", measure)
    outputs = {}
    for competitor in ("smg", "dynamo"):
        outputs[competitor] = scenarios._run_cell(path, 8, competitor)
        assert seen[-1].router["competitor"] == competitor
    assert len(seen) == 2
    smg, dynamo = seen
    assert smg.policy != dynamo.policy
    assert (
        replace(
            smg,
            id=dynamo.id,
            scenario=dynamo.scenario,
            policy=dynamo.policy,
            router=dynamo.router,
        )
        == dynamo
    )
    first = outputs["dynamo"]
    second = scenarios._run_cell(path, 8, "dynamo")
    assert first.parent == second.parent and first != second
