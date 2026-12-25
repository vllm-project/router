"""Fail on incomplete or unmatched work, then compare the same trace across gateways."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from tests.python.e2e.perf.router_policy.log_summary import PROM_LABEL, PROM_SAMPLE
from tests.python.e2e.perf.router_policy.test_router_policy_scenarios import (
    validate_replay,
)


METRICS = {
    "throughput_tok_s": "higher",
    "makespan_seconds": "lower",
    **{
        f"{metric}.{stat}": "lower"
        for metric in ("jct_s", "ttft_s", "tpot_ms", "latency_s")
        for stat in ("mean", "p50", "p95", "p99")
    },
}


def validate_comparison_replay(
    result_dir, rows, *, task_num, expected_inventory, expected_waves
):
    checks = validate_replay(
        result_dir,
        rows,
        task_num=task_num,
        expected_inventory=expected_inventory,
        expected_waves=expected_waves,
    )
    if checks["errors"]:
        return checks
    plan = json.loads((result_dir / "replay-plan.json").read_text())
    tasks = json.loads((result_dir / "summary.json").read_text())["tasks"]
    if tasks["completed"] != task_num or tasks["failed"]:
        checks["errors"].append("incomplete replay tasks")
    checks["completed_tasks"] = tasks["completed"]
    checks["workload_fingerprint"] = plan["workload_fingerprint"]
    by_id = {row["request_id"]: row for row in rows}
    keys = set()
    for task in plan["tasks"]:
        for call in task["requests"]:
            if call["node_type"] != "request":
                continue
            row = by_id[call["runtime_request_id"]]
            if (
                row.get("input_tokens") != call["planned_input_tokens"]
                or row.get("output_tokens") != call["planned_output_tokens"]
            ):
                checks["errors"].append(
                    f"usage differs from plan for {call['source_key']}"
                )
            keys.add((task["source_session_id"], call["source_key"]))
    observed = {}
    for line in (result_dir.parent / "prompt-hashes.jsonl").read_text().splitlines():
        item = json.loads(line)
        key = (item["source_session_id"], item["source_key"])
        if key in observed:
            checks["errors"].append(f"duplicate prompt audit {key}")
        observed[key] = item["sha256"]
    if set(observed) != keys:
        checks["errors"].append("prompt audit differs from replay plan")
    checks["prompt_hashes"] = sorted(
        (session, key, digest) for (session, key), digest in observed.items()
    )
    return checks


def metric_delta(
    root: Path,
    name: str,
    labels: dict | None = None,
    *,
    file="router.prom",
) -> float:
    """Counter increments; missing initial series are zero, missing final series fail."""

    def read(phase):
        samples = []
        for line in (root / phase / file).read_text().splitlines():
            match = PROM_SAMPLE.fullmatch(line.strip())
            if not match or match[1] != name:
                continue
            actual = dict(PROM_LABEL.findall(match[2] or ""))
            if all(actual.get(key) == val for key, val in (labels or {}).items()):
                number = float(match[3])
                if not math.isfinite(number) or number < 0:
                    raise ValueError(f"invalid {name} counter in {phase}/{file}")
                samples.append(number)
        if not samples and phase == "after":
            raise ValueError(f"missing {name} counter in {phase}/{file}")
        return sum(samples)

    delta = read("after") - read("before")
    if delta < 0:
        raise ValueError(f"counter reset: {name}")
    return delta


def feature_evidence(
    root: Path, gateway: str, *, requests: int, prefill_count: int
) -> dict:
    if gateway == "smg":
        evidence = {
            "admitted": metric_delta(
                root, "smg_scheduler_admit_total", {"outcome": "admitted"}
            ),
            "session_headers": metric_delta(
                root, "smg_routing_key_source_total", {"source": "header"}
            ),
            "kv_lookups": metric_delta(root, "smg_kv_index_lookup_seconds_count"),
            "kv_event_batches": metric_delta(
                root, "smg_kv_event_batches_total", {"disposition": "applied"}
            ),
        }
        if evidence["admitted"] < requests:
            raise ValueError(
                f"SMG scheduler did not admit complete workload: {evidence}"
            )
        if prefill_count:
            evidence["nixl_dispatches"] = metric_delta(
                root, "smg_pd_kv_connector_mode_total", {"mode": "nixl"}
            )
            if evidence["nixl_dispatches"] < requests:
                raise ValueError(
                    f"SMG did not dispatch the complete workload through NIXL: {evidence}"
                )
    else:
        evidence = {
            "kv_lookups": metric_delta(
                root, "dynamo_router_overhead_indexer_find_matches_ms_count"
            ),
            "kv_events": metric_delta(
                root,
                "dynamo_component_kv_cache_events_applied",
                {"event_type": "stored", "status": "ok"},
            ),
        }
        log = (root / "router.log").read_text()
        if "ThunderAgent admission enabled" not in log:
            raise ValueError("Dynamo native ThunderAgent classifier did not start")
        probe = json.loads((root / "dynamo-program-probe.json").read_text())
        if not probe["serialized"]:
            raise ValueError("Dynamo did not serialize same-session generation")
        evidence["program_serialization_checks"] = 1
        finals = [
            json.loads(line)
            for line in (root / "dynamo-session-final.jsonl").read_text().splitlines()
        ]
        plan = json.loads((root / "result/replay-plan.json").read_text())
        programs = {
            f"{task['runtime_session_id']}:{node['actor_id']}"
            for task in plan["tasks"]
            for node in task["requests"]
            if node["node_type"] == "request"
        }
        if (
            len(finals) != len(programs)
            or {item["program_id"] for item in finals} != programs
        ):
            raise ValueError("Dynamo did not release every program")
        evidence["program_finalizations"] = len(finals)
        evidence["control_tokens"] = sum(
            item["prompt_tokens"] + item["completion_tokens"] for item in finals
        )

    if prefill_count and gateway != "smg":
        evidence["external_kv_tokens"] = sum(
            metric_delta(
                root,
                "vllm:prompt_tokens_by_source_total",
                {"source": "external_kv_transfer"},
                file=f"engine{i}.prom",
            )
            for i in range(prefill_count, 4)
        )
    if any(value <= 0 for value in evidence.values()):
        raise ValueError(f"{gateway} feature activity was not observed: {evidence}")
    return evidence


def engine_capacities(root: Path) -> list[int]:
    """Read the actual KV token capacity emitted by vLLM for all four engines."""
    capacities = []
    for index in range(4):
        log = (root / f"engine{index}.log").read_text()
        values = re.findall(r"GPU KV cache size:\s*([\d,]+)\s*tokens", log)
        if not values:
            raise ValueError(f"engine{index}: missing vLLM GPU KV cache capacity")
        capacities.append(int(values[-1].replace(",", "")))
    return capacities


def metric_value(stats: dict, key: str) -> float:
    value = stats
    for field in key.split("."):
        value = value[field]
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"invalid metric {key}: {value}")
    return value


def compare(smg: dict, dynamo: dict) -> dict[str, float]:
    for field in (
        "requests",
        "success",
        "input_tokens",
        "output_tokens",
        "task_num",
        "concurrency",
        "engine_capacities",
        "gpu_memory_limit_mib",
        "kv_cache_memory_bytes",
    ):
        if smg[field] != dynamo[field]:
            raise ValueError(f"unmatched workload or deployment field {field}")
    for field in ("workload_fingerprint", "prompt_hashes", "completed_tasks"):
        if not smg["replay_validation"][field] or (
            smg["replay_validation"][field] != dynamo["replay_validation"][field]
        ):
            raise ValueError(f"unmatched replay evidence {field}")
    gains = {}
    for metric, direction in METRICS.items():
        before, after = metric_value(dynamo, metric), metric_value(smg, metric)
        gains[metric] = (
            100 * (after / before - 1)
            if direction == "higher"
            else 100 * (1 - after / before)
        )
    return gains
