"""Cell summary: TTFT/TPOT/JCT stats, calibration.json, and the printed report."""

from __future__ import annotations

import io
import json
import math
import re
import statistics
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from tests.python.e2e.perf.baseline import BaselineAttempt, BaselineRegression
from tests.python.e2e.perf.router_policy.case_loader import (
    cell_run_suffix,
    router_policy_result_path,
)
from tests.python.e2e.perf.result_metadata import add_missing_metadata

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
    "prefix_cache_hits": ("vllm:prefix_cache_hits_total", {}),
    "prefix_cache_queries": ("vllm:prefix_cache_queries_total", {}),
    "new_prompt_tokens": (
        "vllm:prompt_tokens_by_source_total",
        {"source": "local_compute"},
    ),
}


def print_artifacts(
    out: Path,
    _workers: int,
    *,
    extras: list[tuple[str, Path]] | None = None,
) -> None:
    """Print the run directory and the results copy. Other files stay on disk."""

    entries: list[tuple[str, Path]] = [("cell_dir", out)]
    if extras:
        entries.extend(extras)
    print("ARTIFACTS", flush=True)
    for name, path in entries:
        print(f"  {name}: {path.resolve()}", flush=True)


def publish_calibration(out: Path) -> list[tuple[str, Path]]:
    """Copy calibration.json to the results dir only when its ``ok`` field is true."""

    cal = out / "calibration.json"
    if not cal.is_file():
        return []
    try:
        stats = json.loads(cal.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if not isinstance(stats, dict) or stats.get("ok") is not True:
        return []
    required = ("scenario", "router_policy", "concurrency", "task_num")
    if any(key not in stats for key in required):
        return []
    scenario = stats["scenario"]
    if not isinstance(scenario, str) or not scenario.strip():
        return []
    dest = router_policy_result_path(
        scenario,
        stats["concurrency"],
        stats["task_num"],
        cell_run_suffix(),
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(cal.read_text(encoding="utf-8"), encoding="utf-8")
    return [("results_json", dest)]


def _publish_cell_summary(text: str) -> None:
    """Print the cell summary. Worker, router, and replay lines already went to stderr."""

    print(text, end="" if text.endswith("\n") else "\n", flush=True)


def emit_run_summary(
    run: RouterPolicyStack,
    stats: dict,
    *,
    replay_rc: int | None,
    stalled: bool,
) -> None:
    """Print STATS / ARTIFACTS next to the replay process result."""

    out = run.out
    workers = run.case.worker_count
    # The paired test publishes both arms together after checking their gains.
    paired = getattr(run.case, "program_arm", None) is not None
    summary_extra = [] if paired else publish_calibration(out)
    failed = False
    buf = io.StringIO()
    with redirect_stdout(buf):
        print("\n--- cell summary ---", flush=True)
        print("STATS " + json.dumps(stats), flush=True)
        print_artifacts(out, workers, extras=summary_extra)
        if not stats.get("ok"):
            failed = True
            diagnostics = []
            if replay_rc not in (0, None):
                diagnostics.append(f"replay failed (exit {replay_rc})")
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


def sum_metric(path, name):
    total = 0.0
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        match = METRIC.match(line)
        if match and match.group(1) == name:
            total += float(match.group(3))
    return total


def _counters(
    path: Path,
    selectors: dict[str, tuple[str, dict[str, str]]],
    *,
    missing: float | None = None,
) -> dict[str, float | None]:
    """Sum matching series. Never interpret invalid counters as zero."""

    counters: dict[str, float | None] = dict.fromkeys(selectors, missing)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return dict.fromkeys(selectors)
    invalid: set[str] = set()
    for line in lines:
        match = PROM_SAMPLE.fullmatch(line.strip())
        if not match:
            continue
        for field, (name, required) in selectors.items():
            if match[1] != name:
                continue
            labels = dict(PROM_LABEL.findall(match[2] or ""))
            if any(labels.get(k) != v for k, v in required.items()):
                continue
            try:
                value = float(match[3])
            except ValueError:
                value = math.nan
            total = (counters[field] or 0.0) + value
            if value < 0 or not math.isfinite(total):
                invalid.add(field)
            else:
                counters[field] = total
    for field in invalid:
        counters[field] = None
    return counters


def _worker_deltas(
    run: RouterPolicyStack,
    i: int,
    selectors: dict[str, tuple[str, dict[str, str]]],
) -> dict[str, float | None]:
    before = _counters(run.out / "before" / f"engine{i}.prom", selectors)
    after = _counters(run.out / "after" / f"engine{i}.prom", selectors)
    deltas = {}
    for field, start in before.items():
        end = after[field]
        deltas[field] = (
            end - start
            if start is not None and end is not None and end >= start
            else None
        )
    return deltas


def _prefill_metrics(run: RouterPolicyStack, *, program_pair: bool) -> dict[str, Any]:
    """Summarize interval counters for Prefill workers (all workers when merged)."""

    worker_count = run.case.prefill_count or run.case.worker_count
    selectors = PREFILL_COUNTERS.copy()
    if program_pair:
        selectors["prompt_tokens"] = ("vllm:prompt_tokens_total", {})
        selectors["prompt_tokens_cached"] = ("vllm:prompt_tokens_cached_total", {})
    workers: list[dict[str, Any]] = []
    unavailable: list[str] = []
    for i in range(worker_count):
        deltas = _worker_deltas(run, i, selectors)
        unavailable.extend(f"engine{i}.{k}" for k, v in deltas.items() if v is None)
        workers.append({"worker_index": i, **deltas})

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
    metrics = {
        "prefix_cache_hit_rate": hit_rate,
        "new_prompt_tokens": new_tokens,
        "new_prompt_tokens_max_mean": skew,
        "workers": workers,
        "unavailable_metrics": unavailable,
    }
    if program_pair:
        prompt, cached = total("prompt_tokens"), total("prompt_tokens_cached")
        metrics.update(
            prompt_tokens=prompt,
            prompt_tokens_cached=cached,
            prompt_token_hit_rate=(
                cached / prompt
                if prompt and cached is not None and cached <= prompt
                else None
            ),
        )
    return metrics


def _router_policy_checks(run: RouterPolicyStack) -> dict[str, Any]:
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

    snapshot = run.out / "after/router.prom"
    counters = _counters(snapshot, selectors, missing=0.0)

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


def _check_program_pair(run: RouterPolicyStack, stats: dict[str, Any]) -> None:
    """Verify dispatch, retention and actual P→D transfers before publication."""

    checks = stats["router_policy_checks"]
    errors = checks["errors"]
    if stats["makespan_seconds"] is None:
        errors.append("missing or invalid request timestamps for paired makespan")
    if stats["jct_s"]["n"] not in (None, run.case.task_num):
        errors.append("session duration count differs from the planned task count")
    # A fresh router records one queue-wait sample per Program dispatch.
    # No such series exists on a request-level baseline.
    checks.update(
        _counters(
            run.out / "after/router.prom",
            {
                "program_dispatches": (
                    "vllm_router_agent_aware_queue_wait_seconds_count",
                    {},
                ),
                "armed_ttl_seconds_sum": (
                    "vllm_router_agent_aware_armed_ttl_seconds_sum",
                    {},
                ),
            },
            missing=0.0,
        )
    )
    enabled = run.case.program_arm == "program_scheduling"
    expected = stats["success"] if enabled else 0
    if checks["program_dispatches"] != expected:
        errors.append(
            f"expected {expected} Program dispatches, got {checks['program_dispatches']}"
        )
    if enabled and not checks["armed_ttl_seconds_sum"]:
        errors.append("Program scheduling did not arm a positive retention TTL")
    if stats["prefill"]["prompt_token_hit_rate"] is None:
        errors.append("missing or invalid Prefill prompt token counters")
    if run.case.prefill_count:
        selectors = {
            "external_kv_transfer_tokens": (
                "vllm:prompt_tokens_by_source_total",
                {"source": "external_kv_transfer"},
            )
        }
        transfers = [
            _worker_deltas(run, i, selectors)["external_kv_transfer_tokens"]
            for i in range(run.case.prefill_count, run.case.worker_count)
        ]
        transferred = sum(transfers) if None not in transfers else None
        if transferred is not None and not math.isfinite(transferred):
            transferred = None
        checks["external_kv_transfer_tokens"] = transferred
        if not transferred:
            errors.append("missing, invalid or zero Decode external_kv_transfer tokens")


def pct(values, p):
    ordered = sorted(values)
    if not ordered:
        return None
    rank = (len(ordered) - 1) * p / 100
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def _makespan_seconds(
    ok_rows: list[dict[str, Any]], *, require_all: bool = False
) -> float | None:
    """Replay window: max(finished_at) - min(started_at) over successful requests."""

    starts: list[datetime] = []
    ends: list[datetime] = []
    for row in ok_rows:
        try:
            started = datetime.fromisoformat(row["started_at"])
            finished = datetime.fromisoformat(row["finished_at"])
            if require_all and finished < started:
                return None
        except (KeyError, TypeError, ValueError):
            if require_all:
                return None
            continue
        starts.append(started)
        ends.append(finished)
    if not starts:
        return None
    try:
        span = (max(ends) - min(starts)).total_seconds()
    except TypeError:  # Mixed offset-aware and naive timestamps.
        return None
    if span <= 0:
        return None
    return span


def _quantiles(values: list[float]) -> dict[str, Any]:
    """Quantiles and the actual sample count, same as the orig128 report."""

    return {
        "n": len(values),
        "mean": statistics.fmean(values) if values else None,
        "p50": pct(values, 50),
        "p95": pct(values, 95),
        "p99": pct(values, 99),
    }


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _valid_latency(value: Any) -> bool:
    return _is_number(value) and math.isfinite(value) and value >= 0


def _collect_duration_samples(node: Any, found: list[float]) -> None:
    """Collect numeric ``duration_seconds`` fields. Skip percentile objects."""

    if isinstance(node, list):
        for item in node:
            _collect_duration_samples(item, found)
        return
    if not isinstance(node, dict):
        return
    duration = node.get("duration_seconds")
    if _is_number(duration):
        status = str(node.get("status") or "success").lower()
        if status in {"success", "completed", "ok"}:
            found.append(float(duration))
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
        except (OSError, json.JSONDecodeError):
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
                if _is_number(row.get("duration_seconds"))
            ]
        return _quantiles(samples)

    def pick(*keys: str) -> float | None:
        for key in keys:
            value = precomputed.get(key)
            if _is_number(value):
                return float(value)
        return None

    count = precomputed.get("n", precomputed.get("count"))
    return {
        "n": int(count) if _is_number(count) else None,
        "mean": pick("mean"),
        "p50": pick("p50", "median"),
        "p95": pick("p95"),
        "p99": pick("p99"),
    }


def write_calibration(
    run: RouterPolicyStack,
    *,
    replay_validator: ReplayValidator,
    result_dir: Path,
    replay_rc: int | None,
    wall_seconds: float,
    stalled: bool,
    snapshot_errors: list[str] | None = None,
    baseline: BaselineAttempt | None = None,
) -> None:
    """Write calibration.json from the replay rows, then print the summary."""

    case = run.case
    req_path = result_dir / "requests.jsonl"
    rows = (
        [
            json.loads(line)
            for line in req_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if req_path.is_file()
        else []
    )
    ok = [r for r in rows if r.get("status") == "success"]
    ttft: list[float] = []
    lat: list[float] = []
    tpot_ms: list[float] = []
    expected_tpot = 0
    for row in ok:
        first_token, latency = row.get("ttft_seconds"), row.get("latency_seconds")
        valid_ttft, valid_latency = _valid_latency(first_token), _valid_latency(latency)
        if valid_ttft:
            ttft.append(float(first_token))
        if valid_latency:
            lat.append(float(latency))
        output = row.get("output_tokens") or 0
        if output <= 1:
            continue
        # The denominator includes every successful multi-token request,
        # even when its timing fields are absent or invalid.
        expected_tpot += 1
        if valid_ttft and valid_latency and latency >= first_token:
            sample = 1000.0 * (float(latency) - float(first_token)) / (output - 1)
            if math.isfinite(sample):
                tpot_ms.append(sample)
    output_tokens = sum(r.get("output_tokens") or 0 for r in ok)
    program_arm = getattr(case, "program_arm", None)
    program_pair = program_arm is not None
    makespan = _makespan_seconds(ok, require_all=program_pair)
    worker_requests = []
    cache_hits, cache_queries = [], []
    for i in range(case.worker_count):
        before, after = (
            run.out / "before" / f"engine{i}.prom",
            run.out / "after" / f"engine{i}.prom",
        )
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
        "arm": program_arm or case.policy,
        "returncode": replay_rc,
        "wall_seconds": wall_seconds,
        "makespan_seconds": makespan,
        "throughput_tok_s": (output_tokens / makespan) if makespan else None,
        "ok": replay_rc in (0, None)
        and not stalled
        and bool(rows)
        and len(ok) == len(rows),
        "stalled": stalled,
        "requests": len(rows),
        "success": len(ok),
        "input_tokens": sum(r.get("input_tokens") or 0 for r in ok),
        "output_tokens": sum(r.get("output_tokens") or 0 for r in ok),
        "ttft_s": {
            **_quantiles(ttft),
            "p90": pct(ttft, 90),
            "max": max(ttft) if ttft else None,
        },
        "tpot_ms": _quantiles(tpot_ms),
        "latency_coverage": {
            "ttft_s": {"expected": len(ok), "actual": len(ttft)},
            "tpot_ms": {"expected": expected_tpot, "actual": len(tpot_ms)},
        },
        "jct_s": _jct_quantiles(
            result_dir, ok, require_session=program_pair or case.prefill_count > 0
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
        "prefill": _prefill_metrics(run, program_pair=program_pair),
        "router_policy_checks": _router_policy_checks(run),
        "replay_validation": replay_validator(result_dir, rows, task_num=case.task_num),
    }
    if program_pair:
        failures = [row for row in rows if row.get("status") != "success"]
        stats["failed"] = len(failures)
        # AgentInfer records HTTP client exceptions as "ReadTimeout: ...", etc.
        stats["timeouts"] = sum(
            str(row.get("error")).partition(":")[0].endswith("Timeout")
            or row.get("status") == "timeout"
            for row in failures
        )
        _check_program_pair(run, stats)
    missing_metrics = [
        metric
        for metric in ("ttft_s", "tpot_ms", "jct_s")
        if (stats[metric]["n"] is not None and stats[metric]["n"] <= 0)
        or not all(
            _is_number(stats[metric][quantile])
            and math.isfinite(stats[metric][quantile])
            and stats[metric][quantile] >= 0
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
    if stats["replay_validation"]["errors"]:
        stats["ok"] = False
    if stats["snapshot_errors"]:
        stats["ok"] = False
    stats = add_missing_metadata(
        stats,
        {
            "router_policy": program_arm or case.policy,
            "scenario": case.scenario,
            "topology": "pd_disaggregated" if case.prefill_count else "pd_merged",
            "concurrency": case.concurrency,
            "task_num": case.task_num,
        },
    )
    calibration = run.out / "calibration.json"
    regression = None
    if stats["ok"] and baseline is not None:
        try:
            baseline.check(stats)
        except BaselineRegression as exc:
            regression = exc
            stats["ok"] = False
            stats["baseline_regressions"] = exc.failures
    calibration.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    if regression is not None:
        print_failure_diagnostics(run, hint=str(regression))
        raise regression
    emit_run_summary(
        run,
        stats,
        replay_rc=replay_rc,
        stalled=stalled,
    )
