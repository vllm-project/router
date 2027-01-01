"""Live prefix-KV perf: launch stack from case JSON, then run bench waves.

export MODEL=/path/to/model
pytest tests/python/e2e/perf/grpc --perf-case=rust_grpc
"""

from __future__ import annotations

import os
import sys
from dataclasses import replace

import pytest

from tests.python.e2e.perf.baseline import (
    BaselineAttempt,
    matches_baseline_workload,
    run_with_baseline,
)
from tests.python.e2e.perf.grpc.case_loader import (
    perf_case_selected,
    perf_model_ready,
    use_external_router,
)
from tests.python.e2e.perf.waves import WaveSpec

pytestmark = pytest.mark.e2e


def _case_ready() -> bool:
    if not perf_model_ready() or not perf_case_selected():
        return False
    if use_external_router():
        return bool(os.environ.get("ROUTER_URL", "").strip())
    return True


@pytest.mark.skipif(
    not _case_ready(),
    reason="Set --perf-case and MODEL (env or case JSON); or PERF_EXTERNAL+ROUTER_URL",
)
def test_prefix_kvhit_waves(
    bench_mod,
    perf_stack,
    perf_settings,
    perf_case,
    run_idx: int,
    wave: WaveSpec,
) -> None:
    hit_rate, concurrency, requests = wave.hit_rate, wave.concurrency, wave.requests
    wave_id = bench_mod.wave_result_id(hit_rate, concurrency, requests)
    external = use_external_router()
    external_diagnostic = external and os.environ.get(
        "PERF_EXTERNAL_BASELINE", ""
    ).lower() not in ("1", "true", "yes")
    comparable = not external_diagnostic and matches_baseline_workload(
        perf_settings,
        model=perf_case.model,
        model_dir=perf_case.model_dir,
        tokens=perf_case.bench_tokens,
        max_tokens=perf_case.bench_max_tokens,
    )

    def run(attempt: BaselineAttempt) -> None:
        with perf_stack() as router_url:
            settings = {**perf_settings, "router_url": router_url}
            payload = bench_mod.run_prefix_kvhit_wave(
                settings,
                hit_rate=hit_rate,
                concurrency=concurrency,
                requests=requests,
            )
            with attempt.archive_wave(
                payload,
                suite="grpc",
                results_dir=settings["output_dir"],
                wave_id=wave_id,
                diagnostic_only=not comparable,
            ):
                bench_mod.assert_wave_summary(payload["wave"], requests)
                attempt.check(payload)
        bench_mod.print_wave_summary(
            payload["wave"],
            backend=perf_case.backend,
            run_idx=run_idx,
            hit_rate=hit_rate,
            concurrency=concurrency,
            requests=requests,
        )
        if not comparable:
            return
        result_path = bench_mod.maybe_write_result(
            settings,
            hit_rate=hit_rate,
            concurrency=concurrency,
            requests=requests,
            payload=payload,
        )
        if result_path is not None:
            print(
                f"[perf] wrote result: {result_path.resolve()}",
                file=sys.stderr,
                flush=True,
            )

    config = perf_case.baseline
    if wave.baseline is not None and comparable:
        config = wave.baseline
    if external:
        # A retry would reuse the caches warmed by the previous attempt.
        config = replace(
            config, retry=0, metrics=() if external_diagnostic else config.metrics
        )
    run_with_baseline(config, run)
