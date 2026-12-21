"""Exercise the perf pytest entry points without starting model workers."""

import json
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benches.backend import bench_prefix_kvhit as bench
from tests.python.e2e.perf import path
from tests.python.e2e.perf.baseline import (
    BaselineAttempt,
    BaselineConfig,
    BaselineRegression,
)
from tests.python.e2e.perf.grpc import case_loader as grpc_cases
from tests.python.e2e.perf.grpc import conftest as grpc_fixtures
from tests.python.e2e.perf.grpc import test_prefix_kvhit_perf as grpc_test
from tests.python.e2e.perf.l1_encode import case_loader as l1_cases
from tests.python.e2e.perf.l1_encode import conftest as l1_fixtures
from tests.python.e2e.perf.l1_encode import test_l1_encode as l1_test
from tests.python.e2e.perf.l1_encode.stack_launcher import L1Stack

pytestmark = [pytest.mark.ready, pytest.mark.cpu]

ROUTER_URL = "http://127.0.0.1:1"


@pytest.fixture(autouse=True)
def perf_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(path, "_E2E_DIR", tmp_path)
    monkeypatch.setenv("ROUTER_URL", ROUTER_URL)
    monkeypatch.setenv("MODEL", "")
    for name in (
        "MODEL_DIR",
        "PERF_TOKENS",
        "PERF_MAX_TOKENS",
        "PERF_WARMUP",
        "PERF_EXTERNAL",
        "PERF_EXTERNAL_BASELINE",
        "VLLM_ROUTER_L1_VERIFY",
    ):
        monkeypatch.delenv(name, raising=False)


def _wave_result(requests, *, encode_ms=1, reuse=0.3):
    return {
        "wave": {
            "summary": {
                "count": requests,
                "ttft_ms": {"avg": 100},
                "e2e_ms": {"avg": 100},
                "encode_ms": {"avg": encode_ms, "p50": encode_ms},
                "frontend_ms": {"avg": 3.5},
                "encode_reuse": {"p50": reuse},
            }
        }
    }


@pytest.mark.parametrize(
    "case_file,load,hit_rates,artifact_id",
    [
        (
            grpc_cases.CASES_DIR / "rust_grpc.json",
            grpc_cases.load_case_file,
            (0.99, 0.99),
            "hit099_c4_r8",
        ),
        (
            grpc_cases.CASES_DIR / "rust_grpc.json",
            grpc_cases.load_case_file,
            (0.99, 0.99999),
            "hit099_c4_r8",
        ),
        (l1_cases.CASE_FILE, l1_cases.load_cases, (0.301, 0.302), "hit0.30_c4_r8"),
    ],
    ids=["same-wave", "grpc-hit-rate-tag", "l1-hit-rate-tag"],
)
def test_case_loader_rejects_duplicate_wave_artifacts(
    tmp_path, case_file, load, hit_rates, artifact_id
):
    config = json.loads(case_file.read_text(encoding="utf-8"))
    case = config[0] if isinstance(config, list) else config
    case["bench"].pop("hit_rates", None)
    case["bench"]["waves"] = [
        {
            "hit_rate": hit_rate,
            "concurrency": 4,
            "requests": 8,
            "baseline_metrics": {
                "latency": {
                    "baseline": reference,
                    "direction": "lower",
                    "improvement_pct": 0,
                },
            },
        }
        for hit_rate, reference in zip(hit_rates, (100, 200), strict=True)
    ]
    duplicate_case = tmp_path / case_file.name
    duplicate_case.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate wave artifact ID") as error:
        load(duplicate_case)
    assert artifact_id in str(error.value)


@pytest.mark.parametrize(
    "suite,label,wave_id",
    [
        ("grpc", "python_http", "hit099_c4_r8"),
        ("l1_encode", "l1on", "hit0.30_c4_r8"),
    ],
)
def test_sessions_at_the_same_instant_retain_both_reports(
    monkeypatch, suite, label, wave_id
):
    clock = Mock()
    clock.now.return_value = datetime(2026, 1, 1, 12, 0, 0, 123456, tzinfo=timezone.utc)
    monkeypatch.setattr(path, "datetime", clock)
    root = path.get_perf_results_dir(suite)
    attempt = BaselineAttempt(1, 1, ())
    for diagnostic in (False, True):
        if suite == "grpc":
            case = SimpleNamespace(backend=label)
            directory = Path(grpc_fixtures.perf_output_dir.__wrapped__(case))
        else:
            case = SimpleNamespace(l1_on=True)
            directory = l1_fixtures.l1_output_dir.__wrapped__(case)
        with attempt.archive_wave(
            {},
            suite=suite,
            results_dir=directory,
            wave_id=wave_id,
            diagnostic_only=diagnostic,
        ):
            pass

    reports = sorted(root.glob(f"{label}_*/{wave_id}.json"))
    assert [
        json.loads(p.read_text(encoding="utf-8"))["diagnostic_only"] for p in reports
    ] == [False, True]


@pytest.mark.parametrize("suite", ["grpc", "l1_encode"])
@pytest.mark.parametrize("metric", ["ttft_ms", "e2e_ms", "frontend_ms"])
def test_nonfinite_wave_fails_without_active_baseline(suite, metric):
    payload = _wave_result(8)
    payload["wave"]["summary"][metric]["avg"] = float("inf")
    attempt = BaselineAttempt(1, 1, ())
    with pytest.raises(AssertionError, match=metric):
        with attempt.archive_wave(
            payload,
            suite=suite,
            results_dir=path.get_perf_results_dir(suite),
            wave_id="wave",
        ) as report:
            bench.assert_wave_summary(payload["wave"], 8)
            attempt.check(payload)
    saved = json.loads(report.read_bytes())
    assert saved["ok"] is False
    assert saved["wave"]["summary"][metric]["avg"] is None
    assert saved["nonfinite_metrics"] == [f"wave.summary.{metric}.avg"]


def test_nonfinite_wave_preserves_primary_failure():
    payload = _wave_result(8)
    payload["wave"]["requests_detail"] = [{"tpot_ms": None}, {"tpot_ms": float("nan")}]
    attempt = BaselineAttempt(1, 1, ())
    with pytest.raises(BaselineRegression, match="missed performance targets"):
        with attempt.archive_wave(
            payload,
            suite="grpc",
            results_dir=path.get_perf_results_dir("grpc"),
            wave_id="wave",
        ) as report:
            raise BaselineRegression(1, 1, ["missed target"])
    saved = json.loads(report.read_bytes())
    assert saved["ok"] is False
    assert saved["nonfinite_metrics"] == ["wave.requests_detail[1].tpot_ms"]
    assert saved["wave"]["requests_detail"] == [{"tpot_ms": None}, {"tpot_ms": None}]


@pytest.mark.parametrize(
    "value", [True, "10", pytest.param(10**400, id="huge"), float("inf"), float("nan")]
)
def test_wave_requires_finite_positive_means(value):
    wave = _wave_result(8)["wave"]
    wave["summary"]["ttft_ms"]["avg"] = value
    with pytest.raises(AssertionError, match="ttft_ms"):
        bench.assert_wave_summary(wave, 8)


@pytest.mark.parametrize("runs", [None, "1", "3"])
def test_grpc_collection_rejects_obsolete_repeats(pytestconfig, monkeypatch, runs):
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    if runs is None:
        monkeypatch.delenv("RUNS", raising=False)
    else:
        monkeypatch.setenv("RUNS", runs)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            "tests/python/e2e/perf/grpc",
            "--perf-case=python_http",
            "-k",
            "hit99-c16-r32",
        ],
        cwd=pytestconfig.rootpath,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if runs == "3":
        assert result.returncode == pytest.ExitCode.USAGE_ERROR, result.stdout
        assert "RUNS=3" in result.stderr
        assert "once per sample" in result.stderr
    else:
        assert result.returncode == pytest.ExitCode.OK, result.stderr
        assert result.stdout.count("test_prefix_kvhit_waves[hit99-c16-r32]") == 1


@pytest.mark.parametrize(
    "overrides,comparable",
    [
        ({}, True),
        ({"PERF_TOKENS": "4096", "PERF_WARMUP": "0"}, False),
        ({"PERF_MAX_TOKENS": "32"}, False),
        ({"PERF_WARMUP": "0"}, False),
        ({"MODEL": "custom-model"}, False),
        ({"MODEL_DIR": "other-tokenizer"}, False),
        ({"PERF_EXTERNAL": "1"}, False),
        ({"PERF_EXTERNAL": "1", "PERF_EXTERNAL_BASELINE": "1"}, True),
    ],
    ids=[
        "nightly",
        "short-smoke",
        "output-length",
        "no-warmup",
        "other-model",
        "other-tokenizer",
        "external-diagnostic",
        "external-baseline",
    ],
)
def test_grpc_fixed_baseline_and_publication_require_matching_workload(
    monkeypatch, overrides, comparable
):
    case = grpc_cases.load_case_file(grpc_cases.CASES_DIR / "rust_grpc.json")
    assert case.model
    wave = next(w for w in case.waves if w.hit_rate == 0.99 and w.concurrency == 16)
    for name, value in {"MODEL": case.model, **overrides}.items():
        monkeypatch.setenv(name, value)
    settings = bench.read_perf_settings(
        bench_tokens=case.bench_tokens, bench_max_tokens=case.bench_max_tokens
    )
    output_dir = path.get_perf_results_dir("grpc") / "smoke"
    settings["output_dir"] = str(output_dir)
    payload = _wave_result(wave.requests)
    calls = []

    def measure(settings, **_):
        calls.append(settings["router_url"])
        return payload

    monkeypatch.setattr(bench, "run_prefix_kvhit_wave", measure)
    grpc_test.test_prefix_kvhit_waves(
        bench, lambda: nullcontext(ROUTER_URL), settings, case, wave
    )

    assert calls == [ROUTER_URL]
    archive = next(output_dir.glob("*.json"))
    result = json.loads(archive.read_text(encoding="utf-8"))
    assert ("baseline_comparison" in result) is comparable
    assert result["ok"] is True
    assert result["diagnostic_only"] is (not comparable)


@pytest.mark.parametrize(
    "external,passes_on_third",
    [(False, True), (False, False), (True, True)],
    ids=["managed-pass", "managed-exhausted", "external"],
)
def test_grpc_only_retries_when_it_can_start_a_fresh_stack(
    monkeypatch, external, passes_on_third
):
    case = grpc_cases.load_case_file(grpc_cases.CASES_DIR / "rust_grpc.json")
    wave = next(w for w in case.waves if w.hit_rate == 0.99 and w.concurrency == 16)
    assert case.model and wave.baseline is not None and wave.baseline.retry == 2
    monkeypatch.setenv("MODEL", case.model)
    monkeypatch.setenv("PERF_EXTERNAL", "1" if external else "0")
    if external:
        monkeypatch.setenv("PERF_EXTERNAL_BASELINE", "1")
    settings = bench.read_perf_settings(
        bench_tokens=case.bench_tokens, bench_max_tokens=case.bench_max_tokens
    )
    output_dir = path.get_perf_results_dir("grpc") / "retry"
    settings["output_dir"] = str(output_dir)
    calls = []

    def measure(_settings, **_wave):
        result = _wave_result(wave.requests)
        passes = passes_on_third and len(calls) == 2
        result["wave"]["summary"]["ttft_ms"]["avg"] = 1000 if passes else 1400
        calls.append(result)
        return result

    monkeypatch.setattr(bench, "run_prefix_kvhit_wave", measure)
    args = (bench, lambda: nullcontext(ROUTER_URL), settings, case, wave)
    expected_attempts = 1 if external else 3
    accepted = passes_on_third and not external
    if accepted:
        grpc_test.test_prefix_kvhit_waves(*args)
    else:
        with pytest.raises(
            BaselineRegression,
            match=f"Attempt {expected_attempts}/{expected_attempts} missed performance targets",
        ):
            grpc_test.test_prefix_kvhit_waves(*args)

    assert len(calls) == expected_attempts
    archives = [
        output_dir
        / (
            "hit099_c16_r32.json"
            if number == 0
            else f"hit099_c16_r32-retry-{number}.json"
        )
        for number in range(expected_attempts)
    ]
    assert len(archives) == expected_attempts
    first = json.loads(archives[0].read_text(encoding="utf-8"))
    assert first["baseline_comparison"]["passed"] is False
    assert first["baseline_comparison"]["max_attempts"] == expected_attempts
    assert len(list(output_dir.glob("*.json"))) == expected_attempts
    assert json.loads(archives[-1].read_text(encoding="utf-8"))["ok"] is accepted


def test_l1_functional_failure_archives_measurement_with_no_active_baseline(
    monkeypatch,
):
    case = l1_cases.load_cases()[1]
    wave = next(w for w in case.waves if w.hit_rate == 0.30 and w.concurrency == 4)
    output_dir = path.get_perf_results_dir("l1_encode") / "off"
    output_dir.mkdir(parents=True)
    payload = _wave_result(wave.requests)
    monkeypatch.setattr(bench, "run_prefix_kvhit_wave", lambda *args, **kwargs: payload)
    stack = SimpleNamespace(
        router_url=ROUTER_URL, start=lambda: None, router_log_text=lambda: ""
    )

    with pytest.raises(AssertionError, match="L1 off encode_reuse"):
        l1_test._bind_case(case)().test_l1_encode(stack, case, output_dir, bench, wave)

    archive = next(output_dir.glob("*.json"))
    assert json.loads(archive.read_text(encoding="utf-8")) == dict(
        payload, ok=False, diagnostic_only=False
    )


@pytest.mark.parametrize(
    "setting,value,comparable",
    [
        ("MODEL_DIR", "other-tokenizer", False),
        ("VLLM_ROUTER_L1_VERIFY", "1", False),
        ("VLLM_ROUTER_L1_VERIFY", "true", False),
        ("VLLM_ROUTER_L1_VERIFY", "0", True),
    ],
    ids=["other-tokenizer", "verify-1", "verify-true", "verify-off"],
)
def test_l1_publication_requires_comparable_workload(
    monkeypatch, setting, value, comparable
):
    case = l1_cases.load_cases()[0]
    wave = next(w for w in case.waves if w.hit_rate == 0.30 and w.concurrency == 4)
    monkeypatch.setenv(setting, value)
    output_dir = path.get_perf_results_dir("l1_encode") / "on"
    output_dir.mkdir(parents=True)
    payload = _wave_result(wave.requests)
    monkeypatch.setattr(bench, "run_prefix_kvhit_wave", lambda *args, **kwargs: payload)
    stack = SimpleNamespace(
        router_url=ROUTER_URL,
        start=lambda: None,
        router_log_text=lambda: "L1 enabled",
        l1_metrics_text=lambda: "",
    )

    l1_test._bind_case(case)().test_l1_encode(stack, case, output_dir, bench, wave)

    archive = next(output_dir.glob("*.json"))
    archived = json.loads(archive.read_text(encoding="utf-8"))
    assert archived["wave"] == payload["wave"]
    assert ("baseline_comparison" in archived) is comparable
    assert archived["ok"] is True
    assert archived["diagnostic_only"] is (not comparable)


@pytest.mark.parametrize("warmup", [True, False], ids=["nightly", "cold-baseline"])
def test_l1_retry_starts_fresh_stack(monkeypatch, warmup):
    case = l1_cases.load_cases()[0]
    wave = next(w for w in case.waves if w.hit_rate == 0.30 and w.concurrency == 4)
    if not warmup:
        monkeypatch.setenv("PERF_WARMUP", "0")
        case = replace(
            case,
            baseline=BaselineConfig.from_case(
                {
                    "baseline_metrics": {
                        "wave.summary.encode_ms.avg": {
                            "baseline": 3.5,
                            "direction": "lower",
                            "improvement_pct": 0,
                        },
                    },
                },
                where="cold test baseline",
            ),
        )
    output_dir = path.get_perf_results_dir("l1_encode") / "on"
    output_dir.mkdir(parents=True)
    events = []

    def start():
        if events and events[-1] == "stop":
            events.append("start")

    stack = SimpleNamespace(
        router_url=ROUTER_URL,
        stop=lambda: events.append("stop"),
        start=start,
        router_log_text=lambda: "L1 enabled",
        l1_metrics_text=lambda: "",
    )

    def measure(settings, **_):
        encode_ms = 3 if "measure" in events else 5
        events.append("measure")
        return _wave_result(wave.requests, encode_ms=encode_ms)

    monkeypatch.setattr(bench, "run_prefix_kvhit_wave", measure)
    l1_test._bind_case(case)().test_l1_encode(stack, case, output_dir, bench, wave)

    first_start = [] if warmup else ["stop", "start"]
    assert events == [*first_start, "measure", "stop", "start", "measure"]
    attempts = [
        output_dir / "hit0.30_c4_r8.json",
        output_dir / "hit0.30_c4_r8-retry-1.json",
    ]
    comparisons = [
        json.loads(p.read_text(encoding="utf-8"))["baseline_comparison"]
        for p in attempts
    ]
    assert [comparison["passed"] for comparison in comparisons] == [False, True]
    assert all(
        json.loads(p.read_text(encoding="utf-8"))["diagnostic_only"] is (not warmup)
        for p in attempts
    )


def test_l1_next_wave_recovers_after_retry_start_fails(monkeypatch):
    case = l1_cases.load_cases()[0]
    waves = [w for w in case.waves if w.hit_rate == 0.30 and w.concurrency in (4, 16)]
    output_dir = path.get_perf_results_dir("l1_encode") / "on"
    output_dir.mkdir(parents=True)
    stack = L1Stack(case, case.model)
    launches = []
    proc = SimpleNamespace(alive=lambda: True, stop=lambda: None)

    def launch(l1_on):
        launches.append(l1_on)
        if len(launches) == 2:
            raise TimeoutError("retry startup timed out")
        stack._worker = stack._router = proc

    def measure(_settings, *, requests, **kwargs):
        if stack._router is None:
            raise ConnectionError("shared router is stopped")
        return _wave_result(requests, encode_ms=20 if len(launches) == 1 else 1)

    monkeypatch.setattr(stack, "_launch", launch)
    monkeypatch.setattr(stack, "router_log_text", lambda: "L1 enabled")
    monkeypatch.setattr(stack, "l1_metrics_text", lambda: "")
    monkeypatch.setattr(bench, "run_prefix_kvhit_wave", measure)
    stack.start()
    test = l1_test._bind_case(case)().test_l1_encode

    with pytest.raises(TimeoutError, match="retry startup timed out"):
        test(stack, case, output_dir, bench, waves[0])
    test(stack, case, output_dir, bench, waves[1])

    assert len(launches) == 3
    assert sorted(p.name for p in output_dir.glob("*.json")) == [
        "hit0.30_c16_r32.json",
        "hit0.30_c4_r8.json",
    ]
