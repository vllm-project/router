"""Paired HTTP AgentX replays on four L4s with fresh engines per arm."""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import pytest

from tests.python.e2e.perf.router_policy.case_loader import (
    RouterPolicyCase,
    cell_run_suffix,
    load_router_policy_case,
    prepare_trace,
)
from tests.python.e2e.perf.router_policy.data.extract_agentx_program import (
    TRACE_SHA256,
    TURNS,
    WINDOWS,
)
from tests.python.e2e.perf.router_policy.stack_launcher import run_router_policy_cell
from tests.python.e2e.perf.router_policy.log_summary import publish_calibration
from tests.python.e2e.perf.router_policy.test_router_policy_scenarios import (
    validate_replay,
)

CASES = Path(__file__).parent / "program"


def validate_program_replay(result_dir, rows, *, task_num):
    checks = validate_replay(
        result_dir,
        rows,
        task_num=task_num,
        expected_inventory=(len(WINDOWS), len(WINDOWS) * TURNS),
    )
    if checks["errors"]:
        return checks

    try:
        plan = json.loads((result_dir / "replay-plan.json").read_text(encoding="utf-8"))
        checks["workload_fingerprint"] = plan["workload_fingerprint"]
        summary = json.loads((result_dir / "summary.json").read_text(encoding="utf-8"))
        tasks = summary["tasks"]
        checks["completed_tasks"] = tasks["completed"]
        if tasks["completed"] != task_num or tasks["failed"]:
            checks["errors"].append("incomplete AgentX tasks")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        checks["errors"].append(f"invalid AgentX plan or summary: {exc}")
        return checks
    observed = {row["request_id"]: row for row in rows}
    for task in plan["tasks"]:
        calls = task["requests"]
        actors = {call.get("actor_id") for call in calls}
        if len(calls) != TURNS or len(actors) != 1 or not all(actors):
            checks["errors"].append("expected one serial AgentX actor per task")
            break
        previous = None
        for call in calls:
            row = observed[call["runtime_request_id"]]
            if (
                "send_after" not in call
                or call["send_after"] != previous
                or row.get("input_tokens") != call.get("planned_input_tokens", -1)
                or row.get("output_tokens") != call.get("planned_output_tokens", -1)
            ):
                checks["errors"].append(
                    f"unexpected dependency or usage: {call['source_key']}"
                )
            previous = call["source_key"]
    checks["source_order"] = [task["source_session_id"] for task in plan["tasks"]]
    return checks


def arm_case(case: RouterPolicyCase, arm: str) -> RouterPolicyCase:
    """Keep the request policy and workload identical across cold starts."""
    router = dict(case.router)
    if arm == "cache_aware":
        router.pop("enable_program_scheduling")
        router.pop("program_scheduling_config_json")
    elif arm != "program_scheduling":
        raise ValueError(arm)
    return replace(
        case,
        scenario=f"{case.scenario}_{arm}",
        program_arm=arm,
        router=router,
    )


def run_arm(case: RouterPolicyCase, arm: str, out: Path) -> dict:
    run_router_policy_cell(
        arm_case(case, arm), out_dir=out, replay_validator=validate_program_replay
    )
    return json.loads((out / "calibration.json").read_text(encoding="utf-8"))


def compare(baseline: dict, program: dict) -> dict:
    for field in (
        "requests",
        "success",
        "input_tokens",
        "output_tokens",
        "concurrency",
    ):
        if baseline[field] != program[field]:
            raise ValueError(f"unmatched {field}")
    if (
        baseline["replay_validation"]["source_order"]
        != program["replay_validation"]["source_order"]
    ):
        raise ValueError("unmatched AgentX session order")
    fingerprint = baseline["replay_validation"]["workload_fingerprint"]
    if (
        not fingerprint
        or fingerprint != program["replay_validation"]["workload_fingerprint"]
    ):
        raise ValueError("unmatched AgentX workload fingerprint")

    def reduction(before, after):
        if not all(
            v is not None and math.isfinite(v) and v > 0 for v in (before, after)
        ):
            raise ValueError("invalid paired measurement")
        return 100 * (1 - after / before)

    return {
        "makespan_seconds": reduction(
            baseline["makespan_seconds"], program["makespan_seconds"]
        ),
        **{
            f"{metric}.{stat}": reduction(baseline[metric][stat], program[metric][stat])
            for metric in ("jct_s", "ttft_s")
            for stat in ("mean", "p50", "p95")
        },
    }


@pytest.mark.parametrize("layout", ["pd_merge", "pd_disagg"])
def test_agentx_program_scheduling(layout):
    assert version("vllm").split("+")[0] == "0.30.0"
    case = load_router_policy_case(CASES / f"{layout}.json")
    assert case.router.get("enable_program_scheduling") is True
    assert isinstance(case.router.get("program_scheduling_config_json"), dict)
    ttl = case.kv_retention_ttl_seconds
    assert ttl is not None and math.isfinite(ttl) and ttl > 0
    assert case.trace_type == "agentX" and case.trace_sha256 == TRACE_SHA256
    assert case.task_num == len(WINDOWS) and case.max_inflight == 1 and case.task_waves
    root = case.perf_work_root / f"{case.id}-{cell_run_suffix()}"
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="pair-", dir=root))
    prepare_trace(
        case.trace_path,
        out_dir=out,
        trace_type=case.trace_type,
        expected_sha256=case.trace_sha256,
    )
    baseline = run_arm(case, "cache_aware", out / "cache_aware")
    program = run_arm(case, "program_scheduling", out / "program_scheduling")
    gains = compare(baseline, program)
    (out / "reduction_pct.json").write_text(
        json.dumps(gains, indent=2), encoding="utf-8"
    )
    print(f"{layout} reduction (%): {gains}")
    assert gains["jct_s.mean"] >= 5, gains
    assert gains["makespan_seconds"] >= 5, gains
    for arm in ("cache_aware", "program_scheduling"):
        artifacts = publish_calibration(out / arm)
        assert artifacts, f"missing or invalid calibration in {out / arm}"
        for name, path in artifacts:
            print(f"{arm} {name}: {path}")
