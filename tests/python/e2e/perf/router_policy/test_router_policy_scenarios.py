"""Router policy perf: one pytest cell per concurrency in cases/<policy>.json."""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from tests.python.e2e.perf.baseline import (
    BaselineAttempt,
    BaselineConfig,
    run_with_baseline,
)
from tests.python.e2e.perf.router_policy.case_loader import (
    case_at_concurrency,
    cell_output_dir,
    cell_run_suffix,
    load_case,
    load_router_policy_case,
    prepare_trace,
)
from tests.python.e2e.perf.router_policy.data.extract_agentx_ci import (
    TRACE_FILE as AGENTX_TRACE_FILE,
    WINDOWS,
)
from tests.python.e2e.perf.router_policy.data.extract_agentx_merge_ci import (
    TRACE_FILE as AGENTX_MERGE_TRACE_FILE,
    WINDOWS as MERGE_WINDOWS,
)
from tests.python.e2e.perf.router_policy.stack_launcher import run_router_policy_cell

_AGENTX_WAVE_SIZE = 8
_AGENTX_SOURCES = tuple(f"agentx-{source}" for source in WINDOWS)
_AGENTX_WAVES = tuple(
    frozenset(_AGENTX_SOURCES[start : start + _AGENTX_WAVE_SIZE])
    for start in range(0, len(_AGENTX_SOURCES), _AGENTX_WAVE_SIZE)
)
# AgentInfer 0.2.0, seed 4773. The merged file is in extraction order.
_MERGE_SOURCES = tuple(f"agentx-{source}" for source in MERGE_WINDOWS)
_AGENTX_MERGE_WAVES = tuple(
    frozenset(_MERGE_SOURCES[i] for i in indices)
    for indices in ((3, 12, 2, 14, 9, 0, 11, 1), (6, 4, 10, 15, 13, 8, 5, 7))
)
# The first pinned source in each wave starts with the priming request.
_AGENTX_PRIMING_KEYS = {
    source: f"{source}-00000000-00000000"
    for source in _AGENTX_SOURCES[::_AGENTX_WAVE_SIZE]
}


def _identity(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing or invalid {label}")
    return value


def _records(value: Any, label: str) -> list[dict[str, Any]]:
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, dict) for item in value)
    ):
        raise ValueError(f"missing or invalid {label}")
    return value


def _requests(value: Any, kind_field: str) -> list[dict[str, Any]]:
    records = _records(value, "request nodes")
    if any(
        node.get(kind_field) not in {"request", "timing_dependency"} for node in records
    ):
        raise ValueError("invalid replay node type")
    return [node for node in records if node[kind_field] == "request"]


def _expected_requests(
    result_dir: Path,
    plan: dict[str, Any],
    task_num: int,
    expected_inventory: tuple[int, int] | None,
    expected_waves: tuple[frozenset[str], ...],
) -> set[tuple[str, str]]:
    # AgentInfer writes both artifacts before sending any measured requests.
    # Source keys prevent a truncated plan from defining a smaller expected load.
    source = json.loads(
        (result_dir / "replay-source-analysis.json").read_text(encoding="utf-8")
    )
    sources: dict[str, set[str]] = {}
    for session in _records(source["sessions"], "source sessions"):
        if session.get("replayable") is not True:
            continue
        name = _identity(session.get("source_session_id"), "source session ID")
        keys = [
            _identity(node.get("key"), "source request key")
            for node in _requests(session.get("requests"), "replay_kind")
        ]
        if name in sources or not keys or len(set(keys)) != len(keys):
            raise ValueError("empty or duplicate source request identities")
        sources[name] = set(keys)

    if expected_inventory is not None:
        session_count, request_count = expected_inventory
        if len(sources) != session_count:
            raise ValueError(
                f"source session count mismatch: expected {session_count}, got {len(sources)}"
            )
        observed = sum(len(keys) for keys in sources.values())
        if observed != request_count:
            raise ValueError(
                f"source request count mismatch: expected {request_count}, got {observed}"
            )

    tasks = _records(plan["tasks"], "planned tasks")
    if len(tasks) != task_num:
        raise ValueError(
            f"planned task count mismatch: expected {task_num}, got {len(tasks)}"
        )
    expected: set[tuple[str, str]] = set()
    sessions: set[str] = set()
    request_ids: set[str] = set()
    sampled_sources = []
    for task in tasks:
        session_id = _identity(task.get("runtime_session_id"), "planned session ID")
        source_id = _identity(
            task.get("source_session_id"), "planned source session ID"
        )
        if session_id in sessions or source_id not in sources:
            raise ValueError("duplicate runtime session or unknown source session")
        sessions.add(session_id)
        sampled_sources.append(source_id)
        nodes = _requests(task.get("requests"), "node_type")
        keys = [
            _identity(node.get("source_key"), "planned source key") for node in nodes
        ]
        if len(keys) != len(sources[source_id]) or set(keys) != sources[source_id]:
            raise ValueError(
                f"planned request coverage differs from source session {source_id}"
            )
        if expected_waves == _AGENTX_MERGE_WAVES:
            turns = [f"{source_id}-{index:08d}-00000000" for index in range(4)]
            if keys != turns or any(
                node.get("send_after") != parent
                or node.get("context_after") is not None
                for node, parent in zip(nodes, [None, *turns[:-1]], strict=True)
            ):
                raise ValueError(f"expected four serial AgentX turns in {source_id}")
        elif expected_waves and (prime := _AGENTX_PRIMING_KEYS.get(source_id)):
            if len(nodes) != 3 or prime not in keys:
                raise ValueError(
                    f"planned AgentX fork differs in {source_id}: expected a prime and two branches"
                )
            for node, key in zip(nodes, keys, strict=True):
                parent = None if key == prime else prime
                if node.get("send_after") != parent or node.get(
                    "context_after"
                ) not in (None, parent):
                    raise ValueError(
                        f"planned AgentX fork differs in {source_id}: unexpected dependency for {key}"
                    )
        for node in nodes:
            request_id = _identity(node.get("runtime_request_id"), "planned request ID")
            if request_id in request_ids:
                raise ValueError(f"duplicate planned request ID: {request_id}")
            request_ids.add(request_id)
            expected.add((session_id, request_id))
    # The pinned cases sample one complete source cycle.
    if (expected_inventory is not None or len(tasks) == len(sources)) and Counter(
        sampled_sources
    ) != Counter(sources.keys()):
        raise ValueError("planned sessions do not cover the complete source cycle")
    if expected_waves:
        width = len(expected_waves[0])
        actual_waves = tuple(
            frozenset(sampled_sources[start : start + width])
            for start in range(0, len(sampled_sources), width)
        )
        if actual_waves != expected_waves:
            raise ValueError("planned session waves differ from the pinned workload")
    if expected_inventory is not None and len(expected) != expected_inventory[1]:
        raise ValueError(
            f"planned request count mismatch: expected {expected_inventory[1]}, got {len(expected)}"
        )
    return expected


def validate_replay(
    result_dir: Path,
    rows: list[dict[str, Any]],
    *,
    task_num: int,
    expected_inventory: tuple[int, int] | None,
    expected_waves: tuple[frozenset[str], ...] = (),
    validate_usage: bool = False,
) -> dict[str, Any]:
    """Validate request identities and the pinned AgentX execution plan."""
    errors: list[str] = []
    checks: dict[str, Any] = {
        "expected_source_sessions": expected_inventory[0]
        if expected_inventory is not None
        else None,
        "expected_requests": expected_inventory[1]
        if expected_inventory is not None
        else None,
        "observed_requests": len(rows),
        "distinct_request_ids": 0,
        "errors": errors,
    }
    ids = []
    actual: set[tuple[str, str]] = set()
    invalid_ids = invalid_sessions = 0
    for row in rows:
        try:
            request_id = _identity(row.get("request_id"), "request ID")
        except ValueError:
            invalid_ids += 1
            continue
        ids.append(request_id)
        try:
            session_id = _identity(row.get("session_id"), "session ID")
        except ValueError:
            invalid_sessions += 1
            continue
        actual.add((session_id, request_id))
    checks["distinct_request_ids"] = len(set(ids))
    if invalid_ids:
        errors.append(f"missing or invalid request IDs in {invalid_ids} rows")
    if invalid_sessions:
        errors.append(f"missing or invalid session IDs in {invalid_sessions} rows")
    duplicates = len(ids) - len(set(ids))
    if duplicates:
        errors.append(f"duplicate request IDs in {duplicates} extra rows")
    try:
        plan = json.loads((result_dir / "replay-plan.json").read_text(encoding="utf-8"))
        expected = _expected_requests(
            result_dir, plan, task_num, expected_inventory, expected_waves
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"invalid replay plan/source inventory: {exc}")
        return checks
    checks["expected_requests"] = len(expected)
    if len(rows) != len(expected):
        errors.append(
            f"request count mismatch: expected {len(expected)}, got {len(rows)}"
        )
    if actual != expected:
        errors.append(
            f"request identity mismatch: {len(expected - actual)} missing, {len(actual - expected)} unexpected"
        )
    if validate_usage and not errors:
        checks["workload_fingerprint"] = plan["workload_fingerprint"]
        by_id = {row["request_id"]: row for row in rows}
        for task in plan["tasks"]:
            for node in _requests(task["requests"], "node_type"):
                row = by_id[node["runtime_request_id"]]
                if any(
                    row.get(key) != node[f"planned_{key}"]
                    for key in ("input_tokens", "output_tokens")
                ):
                    errors.append(f"usage differs from plan for {node['source_key']}")
    return checks


def _run_cell(case_file: Path, concurrency: int, competitor: str | None = None) -> Path:
    config = case_at_concurrency(
        load_case(case_file), concurrency, competitor=competitor
    )
    baseline_config = BaselineConfig.from_case(config, where=case_file)
    case = load_router_policy_case(
        case_file.resolve(), concurrency=concurrency, competitor=competitor
    )
    trace_file = case.trace_path.name
    # Independent fixture facts: a truncated import/plan cannot redefine them.
    expected_inventory: tuple[int, int] | None = {
        "tracelab-ci-uniform-28.jsonl": (8, 28),
        AGENTX_TRACE_FILE: (16, 34),
        AGENTX_MERGE_TRACE_FILE: (16, 64),
        "agentx-l4-pd-bypass-c8.jsonl": (8, 38),
    }[trace_file]
    expected_waves = ()
    if trace_file in (AGENTX_TRACE_FILE, AGENTX_MERGE_TRACE_FILE):
        if case.concurrency != _AGENTX_WAVE_SIZE or not case.task_waves:
            raise ValueError("pinned AgentX replay requires eight-session task waves")
        inflight = 2 if trace_file == AGENTX_TRACE_FILE else 1
        if case.max_inflight != inflight:
            raise ValueError(f"pinned AgentX replay requires max_inflight={inflight}")
        expected_waves = (
            _AGENTX_WAVES if trace_file == AGENTX_TRACE_FILE else _AGENTX_MERGE_WAVES
        )
    if (
        case.trace_type == "tracelab"
        and not case.trace_sha256
        and os.environ.get("TRACELAB_JSONL_URL", "").strip()
    ):
        expected_inventory = None
    run_suffix = cell_run_suffix()
    out = cell_output_dir(config, run_suffix=run_suffix)
    # Keep discovery state and replay files isolated when a run suffix is reused.
    program = "program_scheduling" in case.router
    if competitor or program or baseline_config.metrics:
        out.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="execution-", dir=out))
    case = replace(
        case,
        trace_path=prepare_trace(
            case.trace_path,
            out_dir=out,
            trace_type=case.trace_type,
            expected_sha256=case.trace_sha256,
        ),
    )

    validator = partial(
        validate_replay,
        expected_inventory=expected_inventory,
        expected_waves=expected_waves,
        validate_usage=competitor is not None or program,
    )

    def run(attempt: BaselineAttempt) -> Path:
        return run_router_policy_cell(
            case,
            replay_validator=validator,
            out_dir=out / f"attempt-{attempt.number}" if attempt.metrics else out,
            run_suffix=run_suffix,
            baseline=attempt,
        )

    return run_with_baseline(baseline_config, run)


def test_router_policy_replay_cell(
    case_file: Path, concurrency: int, competitor: str | None
):
    """Workers → router → replay; one concurrency from a scenario JSON."""
    _run_cell(case_file, concurrency, competitor)
