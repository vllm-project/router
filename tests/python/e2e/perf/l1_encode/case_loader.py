"""Load the L1 encode perf case (one worker, 16k turns)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tests.python.e2e.perf.baseline import BaselineConfig
from tests.python.e2e.perf.l1_encode.check import wave_id
from tests.python.e2e.perf.waves import WaveSpec, parse_waves

CASES_DIR = Path(__file__).resolve().parent / "cases"
CASE_FILE = CASES_DIR / "qwen3_16k.json"

# Hugging Face id. ``MODEL`` overrides this (local directory or another id).
DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"


@dataclass(frozen=True)
class L1Case:
    path: Path
    model: str
    baseline_model: str
    host: str
    router_port: int
    worker_grpc_port: int
    prometheus_port: int
    router_bin: str | None
    mock_worker_bin: str
    bench_tokens: int
    bench_max_tokens: int
    bench_timeout: float
    turns: int
    waves: tuple[WaveSpec, ...]
    test_name: str
    l1_on: bool
    baseline: BaselineConfig
    baseline_reference: str | None = None


def _optional_str(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def bench_tokens(case: L1Case) -> int:
    return _env_int("PERF_TOKENS", case.bench_tokens)


def bench_max_tokens(case: L1Case) -> int:
    return _env_int("PERF_MAX_TOKENS", case.bench_max_tokens)


def bench_timeout(case: L1Case) -> float:
    return _env_float("PERF_TIMEOUT", case.bench_timeout)


def _parse_l1_mode(raw: Any, *, where: str) -> bool:
    text = str(raw).strip().lower() if raw is not None else ""
    if text == "on":
        return True
    if text == "off":
        return False
    raise ValueError(f"{where}: router.l1 must be 'on' or 'off', got {raw!r}")


def _section(data: dict[str, Any], name: str, where: str) -> dict[str, Any]:
    raw = data.get(name)
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: {name} must be an object")
    return raw


def _relative_bench(bench: dict[str, Any], *, retry: int, where: str) -> dict[str, Any]:
    """Keep percentage targets active until the measured L1-off times are known."""
    raw_waves = bench.get("waves")
    if not isinstance(raw_waves, list):
        return bench
    waves = []
    for index, wave in enumerate(raw_waves):
        if not isinstance(wave, dict) or "baseline_metrics" not in wave:
            waves.append(wave)
            continue
        label = f"{where}: bench.waves[{index}]"
        BaselineConfig.from_case({**wave, "retry": retry}, where=label)
        metrics = wave["baseline_metrics"]
        if any(metric["baseline"] is not None for metric in metrics.values()):
            raise ValueError(f"{label}: L1-off references require null fixed baselines")
        # One is a normalized reference, never a millisecond timing target.
        # Each attempt substitutes the actual off measurement before checking.
        waves.append(
            {
                **wave,
                "baseline_metrics": {
                    name: {**metric, "baseline": 1.0}
                    for name, metric in metrics.items()
                },
            }
        )
    return {**bench, "waves": waves}


def _parse_case(item: dict[str, Any], case_path: Path, index: int) -> L1Case:
    where = f"{case_path.name}[{index}]"
    test_name = str(item.get("test_name", "")).strip()
    if not test_name.isidentifier() or not test_name.startswith("test_"):
        raise ValueError(
            f"{where}: test_name must be an identifier starting with 'test_', "
            f"got {test_name!r}"
        )
    env = _section(item, "env", where)
    router = _section(item, "router", where)
    worker = _section(item, "worker", where)
    bench = _section(item, "bench", where)
    if worker.get("backend") != "mock_grpc":
        raise ValueError(f"{where}: L1 CPU perf requires worker.backend 'mock_grpc'")
    shape = str(bench.get("shape", "turns"))
    if shape != "turns":
        raise ValueError(
            f"{where}: L1 encode perf requires bench.shape 'turns', got {shape!r}"
        )
    baseline_model = _optional_str(item.get("model")) or DEFAULT_MODEL
    model = os.environ.get("MODEL", "").strip() or baseline_model
    baseline = BaselineConfig.from_case(item, where=where)
    l1_on = _parse_l1_mode(router.get("l1"), where=where)
    baseline_reference = _optional_str(item.get("baseline_reference"))
    if baseline_reference not in (None, "l1_off"):
        raise ValueError(f"{where}: baseline_reference must be 'l1_off'")
    if baseline_reference:
        if not l1_on or baseline.metrics:
            raise ValueError(
                f"{where}: relative references require L1 on and wave targets"
            )
        bench = _relative_bench(bench, retry=baseline.retry, where=where)
    return L1Case(
        path=case_path,
        model=model,
        baseline_model=baseline_model,
        host=str(env.get("host", "127.0.0.1")),
        router_port=int(router.get("port", 30000)),
        worker_grpc_port=int(worker.get("grpc_port", 50051)),
        prometheus_port=int(router.get("prometheus_port", 29000)),
        router_bin=_optional_str(router.get("bin")),
        mock_worker_bin=str(
            worker.get("bin") or "target/release/examples/mock_vllm_rs_serve"
        ),
        bench_tokens=int(bench.get("tokens", 16384)),
        bench_max_tokens=int(bench.get("max_tokens", 64)),
        bench_timeout=float(bench.get("timeout", 1800)),
        turns=int(bench.get("turns", 8)),
        waves=parse_waves(
            bench, retry=baseline.retry, where=where, artifact_id=wave_id
        ),
        test_name=test_name,
        l1_on=l1_on,
        baseline=baseline,
        baseline_reference=baseline_reference,
    )


def load_cases(path: Path | None = None) -> tuple[L1Case, ...]:
    """One case per top-level ``test_name``. Each test fixes L1 on or off."""
    case_path = path or CASE_FILE
    data = json.loads(case_path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"{case_path}: root must be a non-empty array")
    cases: list[L1Case] = []
    seen: set[str] = set()
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"{case_path.name}[{index}] must be an object")
        case = _parse_case(item, case_path, index)
        if case.test_name in seen:
            raise ValueError(
                f"{case_path.name}[{index}]: duplicate test_name {case.test_name!r}"
            )
        seen.add(case.test_name)
        cases.append(case)
    return tuple(cases)
