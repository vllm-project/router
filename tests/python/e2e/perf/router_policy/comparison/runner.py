"""L4×4 C8 comparison with SMG and Dynamo."""

from __future__ import annotations

import csv
import json
import os
import subprocess
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

from tests.python.e2e.perf.router_policy.case_loader import RouterPolicyCase
from tests.python.e2e.perf.router_policy.comparison.measurements import (
    compare,
    engine_capacities,
    feature_evidence,
)
from tests.python.e2e.perf.router_policy.log_summary import (
    ReplayValidator,
    publish_result,
)
from tests.python.e2e.perf.router_policy.stack_launcher import run_router_policy_cell
from tests.python.helpers.process import graceful_stop

L4_MEMORY_MIB = 23034
KV_BYTES = 12 * 1024**3


def gateway_versions() -> dict[str, str]:
    versions = {}
    for line in Path(__file__).with_name("requirements.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        name, expected = line.split("==")
        actual = version(name)
        if actual.split("+")[0] != expected:
            raise RuntimeError(f"{name} requires {expected}, found {actual}")
        versions[name] = actual
    return versions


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


def run_arm(case, gateway, out, command, devices, validator):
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
            graceful_stop(monitor, timeout=15)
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
        out, gateway, requests=stats["requests"], prefill_count=case.prefill_count
    )
    stats["engine_capacities"] = engine_capacities(out)
    assert stats["engine_capacities"] == [87376] * 4, stats["engine_capacities"]
    stats["gpu_peak_mib"] = peak
    stats["gpu_memory_limit_mib"] = L4_MEMORY_MIB
    stats["kv_cache_memory_bytes"] = KV_BYTES
    return stats


def run_comparison(
    case: RouterPolicyCase, order: list[str], out: Path, validator: ReplayValidator
) -> Path:
    assert sorted(order) == ["dynamo", "smg"]
    assert case.concurrency == 8 and case.worker_count == 4
    assert case.per_worker["kv_cache_memory_bytes"] == KV_BYTES
    versions = gateway_versions()
    layout = "pd_disagg" if case.prefill_count else "pd_merge"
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
    failures = {}
    for gateway in order:
        try:
            stats = run_arm(case, gateway, out / gateway, command, devices, validator)
            stats["versions"] = versions
            (out / gateway / "comparison-arm.json").write_text(
                json.dumps(stats, indent=2)
            )
            results[gateway] = stats
        except (Exception, SystemExit) as exc:
            if isinstance(exc, SystemExit) and exc.code != 1:
                raise
            failures[gateway] = f"{type(exc).__name__}: {exc}"
    if failures:
        (out / "comparison.json").write_text(
            json.dumps({"layout": layout, "failures": failures}, indent=2)
        )
        raise RuntimeError(f"Gateway validation failed: {failures}")
    report = {
        "layout": layout,
        "smg_gain_over_dynamo_percent": compare(results["smg"], results["dynamo"]),
    }
    (out / "comparison.json").write_text(json.dumps(report, indent=2))
    for stats in results.values():
        publish_result(stats)
    print(json.dumps(report, indent=2), flush=True)
    return out
