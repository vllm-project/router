"""L1 prefix encoding cache perf: Qwen3-4B-Instruct-2507, 16k, shape turns.

Each ``test_name`` in the case JSON is one pytest class. Stacks start lazily;
gated L1-on attempts measure fresh L1-off and L1-on stacks separately.

    cargo build --release --example mock_vllm_rs_serve
    # optional local snapshot; default is Qwen/Qwen3-4B-Instruct-2507
    # export MODEL=/path/to/Qwen3-4B-Instruct-2507
    pytest -sv tests/python/e2e/perf/l1_encode/test_l1_encode.py::test_qwen3_16k_l1on \\
        -k "hit0.30 and c4"
"""

from __future__ import annotations

import os
import sys
from dataclasses import replace

import pytest

from tests.python.e2e.perf.baseline import (
    BaselineAttempt,
    BaselineConfig,
    matches_baseline_workload,
    run_with_baseline,
)
from tests.python.e2e.perf.l1_encode.case_loader import (
    bench_max_tokens,
    bench_timeout,
    bench_tokens,
    load_cases,
)
from tests.python.e2e.perf.l1_encode.check import (
    check_encode_reuse,
    check_l1_startup_log,
    format_scenario_result,
    l1_bypass_lines,
    reference_comparison,
    wave_id,
    write_result,
)
from tests.python.e2e.perf.waves import WaveSpec
from tests.python.e2e.perf.l1_encode.stack_launcher import L1Stack

pytestmark = pytest.mark.cpu


def _off_reference(l1_stack, case, settings, bench_mod, wave):
    """Measure the same wave with L1 off, independently of pytest case ordering."""
    l1_stack.stop()
    reference = L1Stack(replace(case, l1_on=False, baseline_reference=None), case.model)
    try:
        reference.prepare()
        reference.start()
        payload = bench_mod.run_prefix_kvhit_wave(
            {**settings, "router_url": reference.router_url},
            hit_rate=wave.hit_rate,
            concurrency=wave.concurrency,
            requests=wave.requests,
            shape="turns",
            turns=case.turns,
        )
        log = reference.router_log_text()
    finally:
        reference.stop()
    payload.update(backend="cpu_mock", worker_backend="mock_grpc", l1_enabled=False)
    return payload, log


def _bind_case(case):
    class _L1Test:
        l1_case = case

        def test_l1_encode(
            self,
            l1_stack,
            l1_case,
            l1_output_dir,
            bench_mod,
            wave: WaveSpec,
        ) -> None:
            hit_rate, concurrency, requests = (
                wave.hit_rate,
                wave.concurrency,
                wave.requests,
            )
            l1_on = l1_case.l1_on
            os.environ["ROUTER_URL"] = l1_stack.router_url
            os.environ["MODEL"] = l1_case.model
            settings = bench_mod.read_perf_settings(
                backend_label=f"{case.test_name}_cpu_mock",
                bench_tokens=bench_tokens(l1_case),
                bench_max_tokens=bench_max_tokens(l1_case),
                bench_timeout=bench_timeout(l1_case),
            )
            row_id = wave_id(hit_rate, concurrency, requests)
            verifying_l1 = l1_on and os.environ.get("VLLM_ROUTER_L1_VERIFY") in (
                "1",
                "true",
            )
            comparable = (
                not verifying_l1
                and (
                    getattr(l1_stack, "tokenizer_source", l1_case.baseline_model)
                    == l1_case.baseline_model
                )
                and matches_baseline_workload(
                    settings,
                    model=l1_case.baseline_model,
                    model_dir=getattr(
                        l1_stack, "tokenizer_dir", l1_case.baseline_model
                    ),
                    tokens=l1_case.bench_tokens,
                    max_tokens=l1_case.bench_max_tokens,
                )
            )

            def run(attempt: BaselineAttempt) -> None:
                reference = None
                if (
                    comparable
                    and l1_case.baseline_reference == "l1_off"
                    and attempt.metrics
                ):
                    reference, reference_log = _off_reference(
                        l1_stack, l1_case, settings, bench_mod, wave
                    )
                if attempt.number > 1 or (attempt.metrics and not settings["warmup"]):
                    l1_stack.stop()
                l1_stack.start()
                try:
                    payload = bench_mod.run_prefix_kvhit_wave(
                        settings,
                        hit_rate=hit_rate,
                        concurrency=concurrency,
                        requests=requests,
                        shape="turns",
                        turns=l1_case.turns,
                    )
                except SystemExit as exc:
                    raise AssertionError(f"CPU L1 benchmark failed: {exc}") from None

                payload.update(
                    backend="cpu_mock",
                    worker_backend="mock_grpc",
                    l1_enabled=l1_on,
                    tokenizer_source=getattr(
                        l1_stack, "tokenizer_source", l1_case.model
                    ),
                    tokenizer_dir=settings["model_dir"],
                )
                if reference is not None:
                    payload["reference"] = reference
                with attempt.archive_wave(
                    payload,
                    suite="l1_encode",
                    results_dir=l1_output_dir,
                    wave_id=row_id,
                    diagnostic_only=not comparable,
                ):
                    summary = bench_mod.assert_wave_summary(payload["wave"], requests)
                    if reference is not None:
                        off = bench_mod.assert_wave_summary(reference["wave"], requests)
                        check_encode_reuse(off, l1_on=False, hit_rate=hit_rate)
                        check_l1_startup_log(reference_log, l1_on=False)
                        attempt = reference_comparison(attempt, payload, reference)
                    check_encode_reuse(summary, l1_on=l1_on, hit_rate=hit_rate)
                    check_l1_startup_log(l1_stack.router_log_text(), l1_on=l1_on)
                    if l1_on:
                        bad = l1_bypass_lines(l1_stack.l1_metrics_text())
                        if bad:
                            raise AssertionError(
                                "L1 skipped the tree (vllm_tokenizer_l1_bypasses_total):\n"
                                + "\n".join(bad)
                            )
                    attempt.check(payload)

                artifact = (
                    write_result(l1_output_dir, row_id, payload) if comparable else None
                )
                print(
                    format_scenario_result(
                        scenario_id=f"{case.test_name}/{row_id}",
                        summary=summary,
                        artifact=artifact,
                    ),
                    file=sys.stderr,
                    flush=True,
                )

            config = l1_case.baseline
            if verifying_l1:
                config = BaselineConfig(retry=0, metrics=())
            elif wave.baseline is not None and comparable:
                config = wave.baseline
            run_with_baseline(config, run)

    _L1Test.__name__ = case.test_name
    _L1Test.__qualname__ = case.test_name
    return _L1Test


for _case in load_cases():
    globals()[_case.test_name] = _bind_case(_case)
