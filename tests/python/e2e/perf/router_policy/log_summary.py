"""Cell summary: TTFT/TPOT/JCT stats, calibration.json, and the printed report."""

from __future__ import annotations

import io
import json
import math
import re
import statistics
import sys
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from tests.python.e2e.perf.baseline import BaselineAttempt, BaselineRegression
from tests.python.e2e.perf.router_policy.case_loader import (
    RUN_SUFFIX_ENV,
    cell_run_suffix,
    router_policy_result_path,
)
from tests.python.e2e.perf.result_metadata import add_missing_metadata
from tests.python.e2e.perf.result_json import (
    finite_json,
    is_finite_number,
    write_result_json,
)

if TYPE_CHECKING:
    from tests.python.e2e.perf.router_policy.stack_launcher import RouterPolicyStack


class ReplayValidator(Protocol):
    """Validate replay rows before publishing a cell's measurements."""

    def __call__(
        self, result_dir: Path, rows: list[dict[str, Any]], *, task_num: int
    ) -> dict[str, Any]: ...


METRIC = re.compile(r"^([a-zA-Z0-9_:]+)(\{[^}]*\})?\s+([0-9.eE+-]+)$")
PROM_SAMPLE = re.compile(r"([a-zA-Z_:][a-zA-Z0-9_:]*)(\{.*\})?\s+(\S+)(?:\s+\S+)?")
PROM_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')
PREFILL_COUNTERS = {
    "vllm:prefix_cache_hits_total": "prefix_cache_hits",
    "vllm:prefix_cache_queries_total": "prefix_cache_queries",
    "vllm:prompt_tokens_by_source_total": "new_prompt_tokens",
}


def print_artifacts(
    out: Path,
    _workers: int,
    *,
    extras: list[tuple[str, Path]] | None = None,
) -> None:
    """Print the run directory and the published result path."""

    entries: list[tuple[str, Path]] = [("cell_dir", out)]
    if extras:
        entries.extend(extras)
    print("ARTIFACTS", flush=True)
    for name, path in entries:
        print(f"  {name}: {path.resolve()}", flush=True)


def _write_results_summary(
    stats: dict[str, Any], *, run_suffix: str | None = None
) -> list[tuple[str, Path]]:
    """Publish the current attempt even if its local calibration could not be saved."""
    required = ("scenario", "router_policy", "concurrency", "task_num")
    if any(key not in stats for key in required):
        return []
    scenario = stats["scenario"]
    if not isinstance(scenario, str) or not scenario.strip():
        return []
    attempt = stats.get("attempt")
    if attempt is None:
        comparison = stats.get("baseline_comparison")
        attempt = comparison.get("attempt", 1) if isinstance(comparison, dict) else 1
    if type(attempt) is not int or attempt < 1:
        return []
    timestamp = stats.get("timestamp")
    if timestamp is None:
        timestamp = cell_run_suffix(run_suffix=run_suffix)
    elif not isinstance(timestamp, str) or not re.fullmatch(
        r"[0-9]{8}_[0-9]{6}(?:_[0-9]{6})?", timestamp
    ):
        return []
    dest = router_policy_result_path(
        scenario,
        stats["concurrency"],
        stats["task_num"],
        timestamp,
        retry=attempt - 1,
    )
    write_result_json(dest, stats)
    return [("results_json", dest)]


def _publish_cell_summary(text: str) -> None:
    """Print the cell summary. Worker, router, and replay lines already went to stderr."""

    print(text, end="" if text.endswith("\n") else "\n", flush=True)


def _warn_result_error(out: Path, exc: Exception) -> None:
    print(
        f"[perf] Could not save performance result for {out}: {exc}",
        file=sys.stderr,
        flush=True,
    )


def emit_run_summary(
    run: RouterPolicyStack,
    stats: dict,
    *,
    replay_rc: int | None,
    stalled: bool,
    regression: BaselineRegression | None = None,
) -> None:
    """Print STATS / ARTIFACTS next to the replay process result."""

    out = run.out
    workers = run.case.worker_count
    failed = not stats.get("ok")
    try:
        if error := getattr(run.case, "result_dir_error", None):
            raise OSError(error)
        summary_extra = _write_results_summary(
            stats, run_suffix=getattr(run, "env", {}).get(RUN_SUFFIX_ENV)
        )
    except (OSError, TypeError, ValueError) as exc:
        if not failed:
            raise
        _warn_result_error(out, exc)
        summary_extra = []
    buf = io.StringIO()
    with redirect_stdout(buf):
        print("\n--- cell summary ---", flush=True)
        # A failed archive may contain a value that cannot be serialized.
        print("STATS " + json.dumps(stats, default=lambda _: None), flush=True)
        print_artifacts(out, workers, extras=summary_extra)
        if failed:
            diagnostics = []
            if regression is not None:
                diagnostics.append(str(regression))
            if replay_rc not in (0, None):
                diagnostics.append(f"replay failed (exit {replay_rc})")
            if stats.get("nonfinite_metrics"):
                diagnostics.append(
                    "non-finite measurements: " + ", ".join(stats["nonfinite_metrics"])
                )
            if stats.get("missing_latency_metrics"):
                diagnostics.append(
                    "missing latency measurements: "
                    + ", ".join(stats["missing_latency_metrics"])
                )
            if stats.get("incomplete_latency_metrics"):
                coverage = stats["latency_coverage"]
                diagnostics.append(
                    "incomplete latency measurements: "
                    + ", ".join(
                        f"{metric}={coverage[metric]['actual']}/{coverage[metric]['expected']}"
                        for metric in stats["incomplete_latency_metrics"]
                    )
                )
            diagnostics.extend(
                f"replay completeness: {error}"
                for error in stats.get("replay_validation", {}).get("errors", [])
            )
            diagnostics.extend(stats.get("router_policy_checks", {}).get("errors", []))
            diagnostics.extend(stats.get("snapshot_errors", []))
            if stalled or stats["success"] != stats["requests"]:
                diagnostics.append("stalled or non-success rows in requests.jsonl")
            for diagnostic in diagnostics or ["cell was not ok"]:
                print(f"DIAGNOSTIC {diagnostic}", flush=True)
    _publish_cell_summary(buf.getvalue())
    if regression is not None:
        raise regression
    if failed:
        raise SystemExit(1)


def print_failure_diagnostics(run: RouterPolicyStack, *, hint: str = "") -> None:
    """Print the failure summary. The caller stops the stack first."""

    out = run.out
    workers = run.case.worker_count
    print("\n--- cell summary (worker/router streams stopped) ---", flush=True)
    if hint:
        print(f"DIAGNOSTIC {hint}", flush=True)
    print_artifacts(out, workers)


def _metric_lines(
    path: Path, captured: dict[str, str] | None = None
) -> list[str] | None:
    """With live capture data, never fall back to files from an earlier run."""
    if captured is not None:
        text = captured.get(path.name)
        return text.splitlines() if text is not None else None
    try:
        return path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None


def sum_metric(lines: list[str] | None, name: str) -> float | None:
    if lines is None:
        return None
    total = 0.0
    for line in lines:
        match = METRIC.match(line)
        if match and match.group(1) == name:
            total += float(match.group(3))
    return total


def _prefill_counters(lines: list[str] | None) -> dict[str, float | None]:
    """Read token counters, preserving missing or invalid samples as unknown."""

    counters: dict[str, float | None] = dict.fromkeys(PREFILL_COUNTERS.values())
    if lines is None:
        return counters
    invalid: set[str] = set()
    for line in lines:
        match = PROM_SAMPLE.fullmatch(line.strip())
        if not match or match[1] not in PREFILL_COUNTERS:
            continue
        field = PREFILL_COUNTERS[match[1]]
        if field == "new_prompt_tokens":
            labels = dict(PROM_LABEL.findall(match[2] or ""))
            if labels.get("source") != "local_compute":
                continue
        try:
            value = float(match[3])
        except ValueError:
            invalid.add(field)
            continue
        total = (counters[field] or 0.0) + value
        if not math.isfinite(value) or value < 0 or not math.isfinite(total):
            invalid.add(field)
            continue
        counters[field] = total
    for field in invalid:
        counters[field] = None
    return counters


def _prefill_metrics(
    run: RouterPolicyStack, final_metrics: dict[str, str] | None
) -> dict[str, Any]:
    """Summarize interval counters for Prefill workers (all workers when merged)."""

    worker_count = run.case.prefill_count or run.case.worker_count
    workers: list[dict[str, Any]] = []
    unavailable: list[str] = []
    for i in range(worker_count):
        before = _prefill_counters(
            _metric_lines(run.out / "before" / f"engine{i}.prom")
        )
        after = _prefill_counters(
            _metric_lines(run.out / "after" / f"engine{i}.prom", final_metrics)
        )
        worker: dict[str, Any] = {"worker_index": i}
        for field in PREFILL_COUNTERS.values():
            start, end = before[field], after[field]
            if start is None or end is None or end < start:
                worker[field] = None
                unavailable.append(f"engine{i}.{field}")
            else:
                worker[field] = end - start
        workers.append(worker)

    def total(field: str) -> float | None:
        values = [worker[field] for worker in workers]
        if not values or any(value is None for value in values):
            return None
        value = sum(values)
        if not math.isfinite(value):
            unavailable.append(field)
            return None
        return value

    hits = total("prefix_cache_hits")
    queries = total("prefix_cache_queries")
    new_tokens = total("new_prompt_tokens")
    hit_rate = None
    if hits is not None and queries is not None:
        if hits > queries:
            unavailable.append("prefix_cache_hit_rate")
        elif queries > 0:
            hit_rate = hits / queries
    skew = None
    if new_tokens:
        skew = max(worker["new_prompt_tokens"] for worker in workers) / (
            new_tokens / len(workers)
        )
    return {
        "prefix_cache_hit_rate": hit_rate,
        "new_prompt_tokens": new_tokens,
        "new_prompt_tokens_max_mean": skew,
        "workers": workers,
        "unavailable_metrics": unavailable,
    }


def _router_policy_checks(
    run: RouterPolicyStack, final_metrics: dict[str, str] | None
) -> dict[str, Any]:
    """Check index/affinity activity from the final snapshot of this cell's router."""

    checks: dict[str, Any] = {"errors": []}
    if run.case.policy not in {"kv_aware", "kv_aware_aff"}:
        return checks
    placement_metric = "vllm_router_kv_placement_lookups_total"
    selectors = {
        "hit": (placement_metric, {"result": "hit"}),
        "miss": (placement_metric, {"result": "miss"}),
    }
    if run.case.policy == "kv_aware_aff":
        affinity_metric = "vllm_router_prefix_routing_decisions_total"
        affinity_labels = {"policy": "kv_aware", "stage": "regular"}
        outcomes = ("sticky_hit",)
        selectors.update(
            {
                outcome: (affinity_metric, {**affinity_labels, "outcome": outcome})
                for outcome in outcomes
            }
        )

    counters: dict[str, float | None] = dict.fromkeys(selectors, 0.0)
    snapshot = run.out / "after/router.prom"
    lines = _metric_lines(snapshot, final_metrics) or []
    for line in lines:
        match = PROM_SAMPLE.fullmatch(line.strip())
        if not match:
            continue
        labels = dict(PROM_LABEL.findall(match[2] or ""))
        for field, (name, required) in selectors.items():
            if match[1] != name or any(labels.get(k) != v for k, v in required.items()):
                continue
            if counters[field] is None:
                continue
            try:
                value = float(match[3])
            except ValueError:
                value = math.nan
            total = counters[field] + value
            counters[field] = (
                total
                if value >= 0 and math.isfinite(value) and math.isfinite(total)
                else None
            )

    def active(fields):
        values = [counters[field] for field in fields]
        return all(value is not None for value in values) and any(
            value > 0 for value in values
        )

    checks["placement_lookups"] = {field: counters[field] for field in ("hit", "miss")}
    if not active(("hit", "miss")):
        checks["errors"].append(
            "kv_aware ran with zero KV placement lookups against a verified index "
            "(or invalid counters) — check that the router has active KV event "
            "subscriptions and the engine publishes the sha256_cbor contract "
            f"(see #493); snapshot={snapshot}"
        )
    if run.case.policy == "kv_aware_aff":
        checks["affinity"] = {
            "metric": affinity_metric,
            "stage": affinity_labels["stage"],
            **{outcome: counters[outcome] for outcome in outcomes},
        }
        if not active(outcomes):
            checks["errors"].append(
                f"kv_aware_aff ran with no active {affinity_labels['stage']} affinity "
                f"decisions: require nonzero {' or '.join(outcomes)} in {affinity_metric}; "
                f"check session identity and affinity configuration; snapshot={snapshot}"
            )
    return checks


def pct(values, p):
    ordered = sorted(values)
    if not ordered:
        return None
    rank = (len(ordered) - 1) * p / 100
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def _quantiles(values: list[float]) -> dict[str, Any]:
    """Quantiles and the actual sample count, same as the orig128 report."""

    return {
        "n": len(values),
        "mean": statistics.mean(values) if values else None,
        "p50": pct(values, 50),
        "p95": pct(values, 95),
        "p99": pct(values, 99),
    }


def _collect_duration_samples(node: Any, found: list[float]) -> None:
    """Collect numeric ``duration_seconds`` fields. Skip percentile objects."""

    if isinstance(node, list):
        for item in node:
            _collect_duration_samples(item, found)
        return
    if not isinstance(node, dict):
        return
    duration = node.get("duration_seconds")
    if type(duration) in (int, float):
        status = str(node.get("status") or "success").lower()
        if status in {"success", "completed", "ok"}:
            found.append(float(duration) if is_finite_number(duration) else math.nan)
    for key, child in node.items():
        if key == "duration_seconds":
            continue
        _collect_duration_samples(child, found)


def _precomputed_duration(node: Any) -> dict[str, Any] | None:
    if isinstance(node, dict):
        duration = node.get("duration_seconds")
        if isinstance(duration, dict) and any(
            key in duration for key in ("mean", "p50", "p95", "p99")
        ):
            return duration
        for child in node.values():
            found = _precomputed_duration(child)
            if found is not None:
                return found
        return None
    if isinstance(node, list):
        for child in node:
            found = _precomputed_duration(child)
            if found is not None:
                return found
    return None


def _jct_quantiles(
    result_dir: Path, ok_rows: list[dict[str, Any]], *, require_session: bool
) -> dict[str, Any]:
    """Prefer AgentInfer task durations; only merged legacy results may fall back."""

    summary_path = result_dir / "summary.json"
    summary = None
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    tasks = summary.get("tasks") if isinstance(summary, dict) else None
    precomputed = tasks.get("duration_seconds") if isinstance(tasks, dict) else None
    if not isinstance(precomputed, dict):
        if require_session:
            return _quantiles([])
        precomputed = _precomputed_duration(summary)
    if precomputed is None:
        samples: list[float] = []
        _collect_duration_samples(summary, samples)
        if not samples:
            samples = [
                float(row["duration_seconds"])
                for row in ok_rows
                if is_finite_number(row.get("duration_seconds"))
            ]
        return _quantiles(samples)

    def pick(*keys: str) -> float | None:
        for key in keys:
            value = precomputed.get(key)
            if type(value) in (int, float):
                return float(value) if is_finite_number(value) else math.nan
        return None

    count = precomputed.get("n", precomputed.get("count"))
    if count is not None:
        count = int(count) if is_finite_number(count) and count == int(count) else 0
    return {
        "n": count,
        "mean": pick("mean"),
        "p50": pick("p50", "median"),
        "p95": pick("p95"),
        "p99": pick("p99"),
    }


def _validate_success(row: dict[str, Any]) -> float | None:
    """Validate a success record and return TPOT for multi-token outputs."""
    for field in ("input_tokens", "output_tokens"):
        count = row.get(field)
        # Token counts must also be exact in double-precision calculations.
        if type(count) is not int or not 0 <= count < 2**53:
            raise ValueError(f"invalid or missing {field}")
    multi_token = row["output_tokens"] > 1
    for field in ("ttft_seconds", "latency_seconds", "duration_seconds"):
        value = row.get(field)
        if value is None and (
            field == "duration_seconds"
            or (field == "latency_seconds" and not multi_token)
        ):
            continue
        if not is_finite_number(value) or value < 0:
            raise ValueError(f"invalid or missing {field}")
    latency = row.get("latency_seconds")
    if latency is not None and latency < row["ttft_seconds"]:
        raise ValueError("latency_seconds precedes ttft_seconds")
    if not multi_token:
        return None
    tpot = (
        (float(latency) - float(row["ttft_seconds"]))
        / (row["output_tokens"] - 1)
        * 1000.0
    )
    if not math.isfinite(tpot):
        raise ValueError("latency_seconds produced non-finite TPOT")
    return tpot


def _request_interval(row: dict[str, Any]) -> tuple[datetime, datetime] | None:
    if row.get("started_at") is None and row.get("finished_at") is None:
        return None

    def parse(key: str) -> datetime:
        value = row.get(key)
        if not isinstance(value, str):
            raise ValueError(f"invalid {key}")
        # Python 3.10 requires an explicit UTC offset.
        if value.endswith("Z"):
            value = value[:-1] + "+00:00"
        return datetime.fromisoformat(value)

    try:
        start = parse("started_at")
        end = parse("finished_at")
        if end >= start:
            return start, end
    except (TypeError, ValueError):
        pass
    raise ValueError("invalid started_at or finished_at")


def _read_request_rows(
    path: Path,
) -> tuple[list[tuple[int, dict[str, Any]]], list[str]]:
    """Keep complete replay records even if a write stopped mid-line or mid-character."""
    rows = []
    errors: list[str] = []
    try:
        with path.open("rb") as source:
            for number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line.decode("utf-8"))
                except ValueError:
                    errors.append(f"{path.name} line {number}: invalid UTF-8 or JSON")
                    continue
                if not isinstance(row, dict):
                    errors.append(f"{path.name} line {number}: expected a JSON object")
                    continue
                rows.append((number, row))
    except OSError as exc:
        errors.append(f"could not read {path.name}: {exc}")
    return rows, errors


def write_calibration(
    run: RouterPolicyStack,
    *,
    replay_validator: ReplayValidator,
    result_dir: Path,
    replay_rc: int | None,
    wall_seconds: float,
    stalled: bool,
    snapshot_errors: list[str] | None = None,
    final_metrics: dict[str, str] | None = None,
    baseline: BaselineAttempt | None = None,
) -> None:
    """Write calibration.json from the replay rows, then print the summary."""

    case = run.case
    numbered, row_errors = _read_request_rows(result_dir / "requests.jsonl")
    rows = [row for _, row in numbered]
    success = 0
    measured = []
    starts: list[datetime] = []
    ends: list[datetime] = []
    ttft: list[float] = []
    lat: list[float] = []
    tpot_ms: list[float] = []
    expected_tpot = 0
    for number, row in numbered:
        if row.get("status") != "success":
            continue
        # Preserve replay identities and coverage denominators even for bad samples.
        success += 1
        output = row.get("output_tokens")
        if type(output) is int and output > 1:
            expected_tpot += 1
        try:
            tpot = _validate_success(row)
            interval = _request_interval(row)
            if (
                interval
                and starts
                and (interval[0].tzinfo is None) != (starts[0].tzinfo is None)
            ):
                raise ValueError("inconsistent time zones in started_at or finished_at")
        except ValueError as exc:
            row_errors.append(f"requests.jsonl line {number}: {exc}")
            continue
        measured.append(row)
        if interval:
            starts.append(interval[0])
            ends.append(interval[1])
        ttft.append(float(row["ttft_seconds"]))
        if row.get("latency_seconds") is not None:
            lat.append(float(row["latency_seconds"]))
        if tpot is not None:
            tpot_ms.append(tpot)
    output_tokens = sum(r["output_tokens"] for r in measured)
    makespan = (max(ends) - min(starts)).total_seconds() if starts else None
    worker_requests = []
    cache_hits, cache_queries = [], []
    for i in range(case.worker_count):
        before = _metric_lines(run.out / "before" / f"engine{i}.prom")
        after = _metric_lines(run.out / "after" / f"engine{i}.prom", final_metrics)
        start = sum_metric(before, "vllm:request_success_total")
        end = sum_metric(after, "vllm:request_success_total")
        worker_requests.append(
            end - start if start is not None and end is not None else None
        )
        cache_hits.append(sum_metric(after, "vllm:prefix_cache_hits_total"))
        cache_queries.append(sum_metric(after, "vllm:prefix_cache_queries_total"))
    cache_hit_rate = None
    if all(value is not None for value in (*cache_hits, *cache_queries)):
        queries = sum(cache_queries)
        cache_hit_rate = sum(cache_hits) / queries if queries else None
    stats = {
        "arm": case.policy,
        "returncode": replay_rc,
        "wall_seconds": wall_seconds,
        "makespan_seconds": makespan or None,
        "throughput_tok_s": (output_tokens / makespan) if makespan else None,
        "ok": replay_rc in (0, None)
        and not stalled
        and bool(rows)
        and success == len(rows),
        "stalled": stalled,
        "requests": len(rows),
        "success": success,
        "input_tokens": sum(r["input_tokens"] for r in measured),
        "output_tokens": output_tokens,
        "ttft_s": {
            **_quantiles(ttft),
            "p90": pct(ttft, 90),
            "max": max(ttft) if ttft else None,
        },
        "tpot_ms": _quantiles(tpot_ms),
        "latency_coverage": {
            "ttft_s": {"expected": success, "actual": len(ttft)},
            "tpot_ms": {"expected": expected_tpot, "actual": len(tpot_ms)},
        },
        "jct_s": _jct_quantiles(
            result_dir, measured, require_session=case.prefill_count > 0
        ),
        "latency_s": {
            "mean": statistics.mean(lat) if lat else None,
            "p50": pct(lat, 50),
            "p90": pct(lat, 90),
            "max": max(lat) if lat else None,
        },
        "worker_requests": worker_requests,
        "cache_hit_rate": cache_hit_rate,
        "snapshot_errors": list(snapshot_errors or []),
        "prefill": _prefill_metrics(run, final_metrics),
        "router_policy_checks": _router_policy_checks(run, final_metrics),
        "replay_validation": replay_validator(result_dir, rows, task_num=case.task_num),
    }
    missing_metrics = [
        metric
        for metric in ("ttft_s", "tpot_ms", "jct_s")
        if (stats[metric]["n"] is not None and stats[metric]["n"] <= 0)
        or not all(
            is_finite_number(stats[metric][quantile]) and stats[metric][quantile] >= 0
            for quantile in ("mean", "p50", "p95", "p99")
        )
    ]
    if missing_metrics:
        stats["ok"] = False
        stats["missing_latency_metrics"] = missing_metrics
    incomplete_metrics = [
        metric
        for metric, coverage in stats["latency_coverage"].items()
        if coverage["actual"] != coverage["expected"]
    ]
    if incomplete_metrics:
        stats["ok"] = False
        stats["incomplete_latency_metrics"] = incomplete_metrics
    if stats["router_policy_checks"]["errors"]:
        stats["ok"] = False
    if row_errors:
        validation = stats["replay_validation"]
        stats["replay_validation"] = {
            **validation,
            "errors": [*validation["errors"], *row_errors],
        }
    if stats["replay_validation"]["errors"]:
        stats["ok"] = False
    if stats["snapshot_errors"]:
        stats["ok"] = False
    stats = add_missing_metadata(
        stats,
        {
            "router_policy": case.policy,
            "scenario": case.scenario,
            "topology": "pd_disaggregated" if case.prefill_count else "pd_merged",
            "concurrency": case.concurrency,
            "task_num": case.task_num,
            "attempt": baseline.number if baseline is not None else 1,
            "diagnostic_only": False,
        },
    )
    if getattr(case, "result_timestamp", None) is not None:
        stats["timestamp"] = case.result_timestamp
    # Reject invalid derived metrics before a baseline comparison or a failed write.
    stats = finite_json(stats)
    calibration = run.out / "calibration.json"
    regression = None
    if stats["ok"] and baseline is not None:
        try:
            baseline.check(stats)
        except BaselineRegression as exc:
            regression = exc
            stats["ok"] = False
            stats["baseline_regressions"] = exc.failures
    try:
        stats = write_result_json(calibration, stats)
    except (OSError, TypeError, ValueError) as exc:
        if stats["ok"]:
            raise
        _warn_result_error(calibration, exc)
    emit_run_summary(
        run,
        stats,
        replay_rc=replay_rc,
        stalled=stalled,
        regression=regression,
    )
