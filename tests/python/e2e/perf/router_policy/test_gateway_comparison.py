"""L4×4 C8 comparison with SMG and Dynamo."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import tempfile
from dataclasses import replace
from functools import partial
from importlib.metadata import version
from pathlib import Path

import pytest

from tests.python.e2e.perf.router_policy.case_loader import (
    cell_run_suffix,
    load_router_policy_case,
    prepare_trace,
    router_policy_result_path,
)
from tests.python.e2e.perf.router_policy.comparison.measurements import (
    compare,
    engine_capacities,
    feature_evidence,
    validate_comparison_replay,
)
from tests.python.e2e.perf.router_policy.stack_launcher import run_router_policy_cell
from tests.python.e2e.perf.router_policy.test_router_policy_scenarios import (
    _AGENTX_WAVES,
)

CASES = Path(__file__).parent / "comparison"
L4_MEMORY_MIB = 23034
KV_BYTES = 12 * 1024**3
VERSIONS = {
    "vllm": "0.30.0",
    "agentinfer": "0.2.0",
    "smg": "1.14.0",
    "smg-grpc-servicer": "0.15.0",
    "ai-dynamo": "1.6.0",
    "ai-dynamo-runtime": "1.6.0",
}


def gpu_info():
    """Use only the four GPUs visible to this CI/SLURM task."""
    ids = os.environ.get("CUDA_VISIBLE_DEVICES") or "0,1,2,3"
    assert len(ids.split(",")) == 4, f"expected four allocated GPUs: {ids}"
    command = ["nvidia-smi", "-i", ids]
    output = subprocess.check_output(
        [
            *command,
            "--query-gpu=uuid,name,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    devices = list(csv.reader(output.splitlines(), skipinitialspace=True))
    assert len(devices) == 4 and len({gpu[0] for gpu in devices}) == 4, devices
    assert all(int(gpu[2]) >= L4_MEMORY_MIB for gpu in devices), devices
    # vLLM uses the same absolute budget for initialization on H20 and L4.
    utilization = 0.95 * L4_MEMORY_MIB / max(int(gpu[2]) for gpu in devices)
    return command, devices, utilization


def run_arm(case, gateway, out, command, devices):
    out.mkdir(parents=True)
    # In particular on an H20 SLURM allocation, verify the assigned GPUs
    # are free before starting each new engine stack.
    active = subprocess.check_output(
        [
            *command,
            "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    (out / "gpu-start.csv").write_text(active)
    assigned = {gpu[0] for gpu in devices}
    assert not any(
        len(row) >= 2 and row[1] in assigned
        for row in csv.reader(active.splitlines(), skipinitialspace=True)
    ), f"allocated GPUs have live compute processes: {active}"
    router = dict(case.router)
    router["gateway"] = gateway
    arm = replace(
        case,
        router=router,
        scenario=f"{case.scenario}_{gateway}",
        policy={
            "smg": "smg_sticky_cache_aware",
            "dynamo": "dynamo_thunderagent_kv",
        }[gateway],
    )
    inventory = (16, 34) if case.prefill_count else (16, 64)
    waves = _AGENTX_WAVES if case.prefill_count else ()
    validator = partial(
        validate_comparison_replay, expected_inventory=inventory, expected_waves=waves
    )
    with (out / "gpu-memory.csv").open("w") as log:
        monitor = subprocess.Popen(
            [
                *command,
                "--query-gpu=timestamp,uuid,memory.used",
                "--format=csv,noheader,nounits",
                "--loop-ms=1000",
            ],
            stdout=log,
            stderr=log,
        )
        try:
            run_router_policy_cell(arm, out_dir=out, replay_validator=validator)
        finally:
            monitor.terminate()
            try:
                monitor.wait(timeout=15)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait(timeout=15)
    peak = {}
    with (out / "gpu-memory.csv").open() as log:
        for row in csv.reader(log, skipinitialspace=True):
            if len(row) != 3 or not row[2].isdigit():
                continue
            peak[row[1]] = max(peak.get(row[1], 0), int(row[2]))
    assert set(peak) == {gpu[0] for gpu in devices}, peak
    assert all(0 < value <= L4_MEMORY_MIB for value in peak.values()), peak

    stats = json.loads((out / "calibration.json").read_text())
    assert stats["ok"], stats
    stats["feature_evidence"] = feature_evidence(
        out, gateway, requests=inventory[1], prefill_count=case.prefill_count
    )
    stats["engine_capacities"] = engine_capacities(out)
    assert stats["engine_capacities"] == [87376] * 4, stats["engine_capacities"]
    stats["gpu_peak_mib"] = peak
    stats["gpu_memory_limit_mib"] = L4_MEMORY_MIB
    stats["kv_cache_memory_bytes"] = KV_BYTES
    stats["versions"] = {name: version(name) for name in VERSIONS}
    (out / "comparison-arm.json").write_text(json.dumps(stats, indent=2))
    return stats


@pytest.mark.parametrize("layout", ["pd_merge", "pd_disagg"])
def test_gateway_comparison(layout):
    for name, expected in VERSIONS.items():
        assert version(name).split("+")[0] == expected, name
    case = load_router_policy_case(CASES / f"{layout}.json")
    assert case.concurrency == 8 and case.worker_count == 4
    assert case.per_worker["kv_cache_memory_bytes"] == KV_BYTES
    root = case.perf_work_root / f"{case.id}-{cell_run_suffix()}"
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="comparison-", dir=root))
    case = replace(
        case,
        trace_path=prepare_trace(
            case.trace_path,
            out_dir=out,
            trace_type=case.trace_type,
            expected_sha256=case.trace_sha256,
        ),
    )
    command, devices, utilization = gpu_info()
    case = replace(
        case, per_worker={**case.per_worker, "gpu_memory_utilization": utilization}
    )
    (out / "deployment.json").write_text(
        json.dumps(
            {
                "devices": devices,
                "gpu_memory_limit_mib": L4_MEMORY_MIB,
                "worker_config": case.per_worker,
                "prefill_count": case.prefill_count,
                "trace_sha256": case.trace_sha256,
                "concurrency": case.concurrency,
                "seed": case.sample_seed,
                "task_num": case.task_num,
                "gap_scale": case.gap_scale,
                "max_inflight": case.max_inflight,
            },
            indent=2,
        )
    )
    results = {}
    # Rotate cold-start order across layouts.
    order = ("smg", "dynamo") if not case.prefill_count else ("dynamo", "smg")
    failures = {}
    for gateway in order:
        try:
            results[gateway] = run_arm(case, gateway, out / gateway, command, devices)
        except (Exception, SystemExit) as exc:
            if isinstance(exc, SystemExit) and exc.code != 1:
                raise
            failures[gateway] = f"{type(exc).__name__}: {exc}"
    if failures:
        (out / "comparison.json").write_text(
            json.dumps({"layout": layout, "failures": failures}, indent=2)
        )
        pytest.fail(f"Gateway validation failed: {failures}")
    report = {
        "layout": layout,
        "smg_gain_over_dynamo_percent": compare(results["smg"], results["dynamo"]),
    }
    (out / "comparison.json").write_text(json.dumps(report, indent=2))
    for stats in results.values():
        dest = router_policy_result_path(
            stats["scenario"],
            stats["concurrency"],
            stats["task_num"],
            cell_run_suffix(),
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(stats, indent=2))
    print(json.dumps(report, indent=2), flush=True)
