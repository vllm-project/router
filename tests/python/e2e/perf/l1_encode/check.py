"""Checks, scenario ids, printed stats, and result JSON for one L1 wave."""

from __future__ import annotations

import json
from pathlib import Path
from dataclasses import replace
from typing import Any

from tests.python.e2e.perf.baseline import BaselineAttempt, BaselineConfig


def reference_comparison(
    attempt: BaselineAttempt, payload: dict, reference: dict
) -> BaselineAttempt:
    """Gate on/off ratios against one, so job retry keeps a stable target identity."""
    metrics = []
    relative = payload.setdefault("relative", {})
    for metric in attempt.metrics:
        on, off = payload, reference
        for part in metric.path.split("."):
            if (
                not isinstance(on, dict)
                or not isinstance(off, dict)
                or part not in on
                or part not in off
            ):
                raise AssertionError(f"missing paired L1 metric {metric.path}")
            on, off = on[part], off[part]
        # Reuse baseline validation to reject zero/nonfinite reference timings.
        BaselineConfig.from_case(
            {
                "baseline_metrics": {
                    metric.path: {
                        "baseline": off,
                        "direction": "lower",
                        "improvement_pct": 0,
                    }
                }
            },
            where="measured L1-off reference",
        )
        target = relative
        parts = metric.path.split(".")
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = on / off
        metrics.append(replace(metric, path="relative." + metric.path, baseline=1.0))
    return replace(attempt, metrics=tuple(metrics))


def hit_tag(hit_rate: float) -> str:
    """Node-id fragment. The number is the configured hit rate, decimal kept.

    ``hit0-`` selects rate 0. ``hit0`` also matches ``hit0.30`` and ``hit0.99999``.
    """
    if hit_rate <= 0.0:
        return "0"
    if hit_rate >= 0.99:
        return f"{hit_rate:.5f}".rstrip("0").rstrip(".")
    return f"{hit_rate:.2f}"


def wave_id(hit_rate: float, concurrency: int, requests: int) -> str:
    """File stem for one wave. The L1 arm is in the directory (test name), not here."""
    return f"hit{hit_tag(hit_rate)}_c{concurrency}_r{requests}"


def summary_p50(summary: dict[str, Any], key: str) -> float | None:
    block = summary.get(key)
    if isinstance(block, dict) and isinstance(block.get("p50"), (int, float)):
        return float(block["p50"])
    return None


def check_encode_reuse(
    summary: dict[str, Any], *, l1_on: bool, hit_rate: float
) -> None:
    """Structural L1 signal. Encode time is printed, not compared across scenarios."""
    if summary_p50(summary, "encode_ms") is None:
        raise AssertionError(
            "missing wave.summary.encode_ms; start the router with VLLM_ROUTER_STAGES=1"
        )
    reuse = summary_p50(summary, "encode_reuse")
    if reuse is None:
        raise AssertionError(
            "missing wave.summary.encode_reuse; start the router with VLLM_ROUTER_STAGES=1"
        )
    if not l1_on:
        if reuse != 0.0:
            raise AssertionError(f"L1 off encode_reuse p50={reuse}, expected 0")
        return
    if hit_rate <= 0.0:
        if reuse >= 0.02:
            raise AssertionError(
                f"hit 0 encode_reuse p50={reuse}, expected about 0 "
                "(one boundary token out of the prompt)"
            )
        return
    if hit_rate >= 0.99:
        if reuse <= 0.90:
            raise AssertionError(
                f"hit {hit_rate:g} encode_reuse p50={reuse}, expected above 0.90"
            )
        return
    low, high = hit_rate - 0.15, hit_rate + 0.15
    if not low <= reuse <= high:
        raise AssertionError(
            f"hit {hit_rate:g} encode_reuse p50={reuse}, expected near {hit_rate:g} "
            f"({low:.2f}..{high:.2f})"
        )


def check_l1_startup_log(text: str, *, l1_on: bool) -> None:
    """``L1 enabled`` is logged when the router first loads the tokenizer."""
    if l1_on:
        if "L1 disabled for this model" in text:
            raise AssertionError(
                "router logged 'L1 disabled for this model'; this tokenizer cannot use L1"
            )
        if "L1 enabled" not in text:
            raise AssertionError(
                "router did not log 'L1 enabled'. L1 did not attach for this model."
            )
        return
    if "L1 enabled" in text:
        raise AssertionError("L1 off router logged 'L1 enabled'")


def l1_bypass_lines(metrics_text: str) -> list[str]:
    """Prometheus lines where a prompt skipped the L1 tree."""
    bad: list[str] = []
    for line in metrics_text.splitlines():
        if line.startswith("#") or not line.startswith(
            "vllm_tokenizer_l1_bypasses_total"
        ):
            continue
        try:
            value = float(line.split()[-1])
        except ValueError:
            continue
        if value > 0:
            bad.append(line)
    return bad


def write_result(out_dir: Path | None, name: str, body: dict) -> str | None:
    """Write one scenario JSON. Returns the path, or None when saving is off."""
    if out_dir is None:
        return None
    path = Path(out_dir) / f"{name}.json"
    path.write_text(json.dumps(body, indent=2), encoding="utf-8")
    return str(path.resolve())


def _fmt_summary_block(block: Any) -> str:
    if not isinstance(block, dict):
        return "n/a"
    parts: list[str] = []
    for stat in ("min", "p50", "avg", "max"):
        value = block.get(stat)
        if isinstance(value, (int, float)):
            parts.append(f"{stat}={float(value):.3f}")
    return " ".join(parts) if parts else "n/a"


def format_scenario_result(
    *,
    scenario_id: str,
    summary: dict[str, Any],
    artifact: str | None,
) -> str:
    """One scenario's wave stats and the JSON path. No warmup, no cross-scenario summary."""
    lines = [f"[perf] {scenario_id}"]
    lines.extend(
        f"[perf] {key} {_fmt_summary_block(summary.get(key))}"
        for key in ("ttft_ms", "e2e_ms", "encode_ms", "frontend_ms", "encode_reuse")
    )
    lines.append(f"[perf] result path: {artifact or '(not saved)'}")
    return "\n".join(lines)
