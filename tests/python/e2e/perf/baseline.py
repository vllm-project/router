"""Check configured performance improvements and retain each measured attempt."""

from __future__ import annotations

import json
import math
import os
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, TypeVar

from tests.python.e2e.perf.path import get_perf_results_dir, get_perf_run_dir

T = TypeVar("T")

# The opted-in retry plugin observes checks without changing local behavior.
_job_retry_check_observer: ContextVar[Callable[[dict[str, Any]], None] | None] = (
    ContextVar("perf_job_retry_check_observer", default=None)
)


def _is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class MetricBaseline:
    path: str
    baseline: float
    direction: str
    improvement_pct: float
    allow_equal: bool = False


@dataclass(frozen=True)
class BaselineConfig:
    retry: int
    metrics: tuple[MetricBaseline, ...]

    @classmethod
    def from_case(cls, case: dict[str, Any], *, where: str | Path) -> BaselineConfig:
        retry = case.get("retry", 1)
        if type(retry) is not int or retry < 0:
            raise ValueError(f"{where}: retry must be a nonnegative integer")
        raw_metrics = case.get("baseline_metrics", {})
        if not isinstance(raw_metrics, dict):
            raise ValueError(f"{where}: baseline_metrics must be an object")
        metrics = []
        for metric, config in raw_metrics.items():
            label = f"{where}: baseline_metrics[{metric!r}]"
            if not isinstance(config, dict) or not all(
                part.strip() for part in metric.split(".")
            ):
                raise ValueError(f"{label} needs a metric path and a settings object")
            direction = config.get("direction")
            if direction not in ("higher", "lower"):
                raise ValueError(f"{label}.direction must be 'higher' or 'lower'")
            baseline = config.get("baseline")
            if "baseline" not in config or (
                baseline is not None
                and (not _is_finite_number(baseline) or baseline <= 0)
            ):
                raise ValueError(f"{label}.baseline must be a positive number or null")
            improvement = config.get("improvement_pct")
            if baseline is None and improvement is None and "improvement_pct" in config:
                # Both targets can stay unset while collecting calibration data.
                improvement = 0
            if not _is_finite_number(improvement):
                raise ValueError(f"{label}.improvement_pct must be a finite number")
            if direction == "lower" and improvement >= 100:
                raise ValueError(
                    f"{label}.improvement_pct must be below 100 for 'lower'"
                )
            if direction == "higher" and improvement < -100:
                raise ValueError(
                    f"{label}.improvement_pct must be at least -100 for 'higher'"
                )
            allow_equal = config.get("allow_equal", False)
            if type(allow_equal) is not bool:
                raise ValueError(f"{label}.allow_equal must be a boolean")
            if baseline is not None:
                metrics.append(
                    MetricBaseline(
                        metric, baseline, direction, improvement, allow_equal
                    )
                )
        return cls(retry, tuple(metrics))


def matches_baseline_workload(
    settings: dict[str, Any],
    *,
    model: str | None,
    tokens: int,
    max_tokens: int,
    model_dir: str | None = None,
) -> bool:
    return (
        (model is None or settings["model"] == model)
        and settings["model_dir"] == (model_dir or model or settings["model"])
        and settings["tokens"] == tokens
        and settings["max_tokens"] == max_tokens
        and settings["warmup"]
    )


def metric_value(result: dict[str, Any], path: str) -> float | None:
    value: Any = result
    for key in path.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value if _is_finite_number(value) and value >= 0 else None


def improvement_percent(actual: float, baseline: float, direction: str) -> Decimal:
    """Preserve exact percentage boundaries for threshold and paired comparisons."""
    reference = Decimal(str(baseline))
    delta = Decimal(str(actual)) - reference
    if direction == "lower":
        delta = -delta
    return delta * 100 / reference


class BaselineRegression(AssertionError):
    def __init__(
        self,
        attempt: int,
        max_attempts: int,
        failures: list[str],
        *,
        is_threshold_regression: bool = True,
    ) -> None:
        self.failures = failures
        self.is_threshold_regression = is_threshold_regression
        details = "\n".join(failures)
        super().__init__(
            f"Attempt {attempt}/{max_attempts} missed performance targets\n{details}"
        )


@dataclass(frozen=True)
class BaselineAttempt:
    number: int
    max_attempts: int
    metrics: tuple[MetricBaseline, ...]

    def check(self, result: dict[str, Any]) -> None:
        if not self.metrics:
            return
        failures = []
        valid_metrics = True
        comparisons = {}
        for metric in self.metrics:
            actual = metric_value(result, metric.path)
            improvement = None
            passed = False
            if actual is None:
                valid_metrics = False
                failures.append(f"invalid or missing metric {metric.path}")
            else:
                improvement = improvement_percent(
                    actual, metric.baseline, metric.direction
                )
                target = Decimal(str(metric.improvement_pct))
                passed = improvement > target or (
                    metric.allow_equal and improvement == target
                )
                if not passed:
                    comparison = "at least" if metric.allow_equal else "more than"
                    failures.append(
                        f"{metric.path}={actual:g} (baseline {metric.baseline:g}) "
                        f"improved by {improvement:.6g}%, requires {comparison} "
                        f"{metric.improvement_pct:g}%"
                    )
            comparisons[metric.path] = {
                "baseline": metric.baseline,
                "direction": metric.direction,
                "required_improvement_pct": metric.improvement_pct,
                "allow_equal": metric.allow_equal,
                "actual": actual,
                "actual_improvement_pct": None
                if improvement is None
                else float(improvement),
                "passed": passed,
            }
        result["baseline_comparison"] = {
            "attempt": self.number,
            "max_attempts": self.max_attempts,
            "passed": not failures,
            "metrics": comparisons,
        }
        observer = _job_retry_check_observer.get()
        if observer is not None:
            observer(result["baseline_comparison"])
        if failures:
            raise BaselineRegression(
                self.number,
                self.max_attempts,
                failures,
                is_threshold_regression=valid_metrics,
            )

    @contextmanager
    def archive_wave(
        self,
        result: dict[str, Any],
        *,
        suite: str,
        results_dir: str | Path,
        wave_id: str,
        diagnostic_only: bool = False,
    ) -> Iterator[None]:
        """Retain gated attempts, failed measurements, and diagnostic-only runs."""
        passed = False
        try:
            yield
            passed = True
        finally:
            if self.metrics or not passed or diagnostic_only:
                relative_dir = Path(results_dir).relative_to(
                    get_perf_results_dir(suite)
                )
                directory = get_perf_run_dir(suite) / relative_dir / wave_id
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / f"attempt-{self.number}.json"
                path.write_text(json.dumps(result, indent=2), encoding="utf-8")
                print(f"[perf] wrote attempt: {path}", file=sys.stderr, flush=True)


def run_with_baseline(config: BaselineConfig, run: Callable[[BaselineAttempt], T]) -> T:
    """Retry a completed measurement that missed its performance targets."""
    if os.environ.get("ROUTER_PERF_JOB_RETRY") == "1":
        # The opted-in CI plugin persists failed node IDs and asks Buildkite for
        # a new job allocation. Do not spend its retry budget on this machine.
        return run(BaselineAttempt(1, 1, config.metrics))
    attempts = 1 + config.retry if config.metrics else 1
    for number in range(1, attempts):
        try:
            return run(BaselineAttempt(number, attempts, config.metrics))
        except BaselineRegression as exc:
            print(f"[perf] {exc}\n[perf] Retrying.", file=sys.stderr, flush=True)
    return run(BaselineAttempt(attempts, attempts, config.metrics))
