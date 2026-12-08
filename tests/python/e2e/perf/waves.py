"""Load the measured waves shared by the gRPC and L1 suites."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tests.python.e2e.perf.baseline import BaselineConfig


@dataclass(frozen=True)
class WaveSpec:
    hit_rate: float
    concurrency: int
    requests: int
    baseline: BaselineConfig | None = None


def _hit_rate(raw: Any) -> float:
    value = float(raw)
    if not 0 <= value <= 1:
        raise ValueError("hit rate must be between 0 and 1")
    return value


def parse_waves(
    bench: dict[str, Any],
    *,
    retry: int,
    where: str | Path,
    artifact_id: Callable[[float, int, int], str],
) -> tuple[WaveSpec, ...]:
    raw_waves = bench.get("waves")
    if not isinstance(raw_waves, list) or not raw_waves:
        raise ValueError(f"{where}: bench.waves must be a non-empty array")
    if any(not isinstance(wave, dict) for wave in raw_waves):
        raise ValueError(f"{where}: every bench.waves entry must be an object")

    if "hit_rates" in bench:
        rates = bench["hit_rates"]
        if not isinstance(rates, list) or not rates:
            raise ValueError(f"{where}: bench.hit_rates must be a non-empty array")
        if any("hit_rate" in wave for wave in raw_waves):
            raise ValueError(
                f"{where}: use either bench.hit_rates or per-wave hit_rate"
            )
        raw_waves = [{**wave, "hit_rate": rate} for rate in rates for wave in raw_waves]

    waves = []
    seen_ids: set[str] = set()
    for index, wave in enumerate(raw_waves):
        label = f"{where}: bench.waves[{index}]"
        try:
            hit_rate = _hit_rate(wave["hit_rate"])
            concurrency = int(wave["concurrency"])
            requests = int(wave.get("requests", wave.get("tasks")))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"{label}: invalid hit rate, concurrency, or requests"
            ) from exc
        if concurrency < 1 or requests < 1:
            raise ValueError(f"{label}: concurrency and requests must be positive")
        result_id = artifact_id(hit_rate, concurrency, requests)
        if result_id in seen_ids:
            raise ValueError(f"{label}: duplicate wave artifact ID {result_id!r}")
        seen_ids.add(result_id)
        baseline = None
        if "baseline_metrics" in wave:
            baseline = BaselineConfig.from_case({**wave, "retry": retry}, where=label)
        waves.append(WaveSpec(hit_rate, concurrency, requests, baseline))
    return tuple(waves)
