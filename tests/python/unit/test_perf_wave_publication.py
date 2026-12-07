"""Exercise the perf pytest entry points without starting model workers."""

import json
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest

from benches.backend import bench_prefix_kvhit as bench
from tests.python.e2e.perf import path
from tests.python.e2e.perf.baseline import BaselineConfig, BaselineRegression
from tests.python.e2e.perf.grpc import case_loader as grpc_cases
from tests.python.e2e.perf.grpc import test_prefix_kvhit_perf as grpc_test
from tests.python.e2e.perf.l1_encode import case_loader as l1_cases
from tests.python.e2e.perf.l1_encode import test_l1_encode as l1_test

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
    "overrides",
    [
        {},
        {"PERF_TOKENS": "4096", "PERF_WARMUP": "0"},
        {"PERF_MAX_TOKENS": "32"},
        {"PERF_WARMUP": "0"},
        {"MODEL": "custom-model"},
        {"MODEL_DIR": "other-tokenizer"},
    ],
    ids=[
        "nightly",
        "short-smoke",
        "output-length",
        "no-warmup",
        "other-model",
        "other-tokenizer",
    ],
)
def test_grpc_fixed_baseline_and_publication_require_matching_workload(
    monkeypatch, overrides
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
        bench, lambda: nullcontext(ROUTER_URL), settings, case, 1, wave
    )

    assert calls == [ROUTER_URL]
    comparable = not overrides
    assert bool(list(output_dir.glob("*.json"))) is comparable
    archive = next(path.get_perf_run_dir("grpc").rglob("attempt-1.json"))
    result = json.loads(archive.read_text(encoding="utf-8"))
    assert ("baseline_comparison" in result) is comparable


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
    args = (bench, lambda: nullcontext(ROUTER_URL), settings, case, 1, wave)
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
    archives = sorted(path.get_perf_run_dir("grpc").rglob("attempt-*.json"))
    assert len(archives) == expected_attempts
    first = json.loads(archives[0].read_text(encoding="utf-8"))
    assert first["baseline_comparison"]["passed"] is False
    assert first["baseline_comparison"]["max_attempts"] == expected_attempts
    assert bool(list(output_dir.glob("*.json"))) is accepted


def test_l1_functional_failure_archives_measurement_with_no_active_baseline(
    monkeypatch,
):
    case = l1_cases.load_cases()[1]
    wave = next(w for w in case.waves if w.hit_rate == 0.30 and w.concurrency == 4)
    output_dir = path.get_perf_results_dir("l1_encode") / "off"
    output_dir.mkdir(parents=True)
    payload = _wave_result(wave.requests)
    monkeypatch.setattr(bench, "run_prefix_kvhit_wave", lambda *args, **kwargs: payload)
    stack = SimpleNamespace(router_url=ROUTER_URL, router_log_text=lambda: "")

    with pytest.raises(AssertionError, match="L1 off encode_reuse"):
        l1_test._bind_case(case)().test_l1_encode(stack, case, output_dir, bench, wave)

    archive = next(path.get_perf_run_dir("l1_encode").rglob("attempt-1.json"))
    assert json.loads(archive.read_text(encoding="utf-8")) == payload
    assert not list(output_dir.glob("*.json"))


def test_l1_tokenizer_override_keeps_measurement_out_of_dashboard(monkeypatch):
    case = l1_cases.load_cases()[0]
    wave = next(w for w in case.waves if w.hit_rate == 0.30 and w.concurrency == 4)
    monkeypatch.setenv("MODEL_DIR", "other-tokenizer")
    output_dir = path.get_perf_results_dir("l1_encode") / "on"
    output_dir.mkdir(parents=True)
    payload = _wave_result(wave.requests)
    monkeypatch.setattr(bench, "run_prefix_kvhit_wave", lambda *args, **kwargs: payload)
    stack = SimpleNamespace(
        router_url=ROUTER_URL,
        router_log_text=lambda: "L1 enabled",
        l1_metrics_text=lambda: "",
    )

    l1_test._bind_case(case)().test_l1_encode(stack, case, output_dir, bench, wave)

    archive = next(path.get_perf_run_dir("l1_encode").rglob("attempt-1.json"))
    assert json.loads(archive.read_text(encoding="utf-8")) == _wave_result(
        wave.requests
    )
    assert not list(output_dir.glob("*.json"))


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
    stack = SimpleNamespace(
        router_url=ROUTER_URL,
        stop=lambda: events.append("stop"),
        start=lambda: events.append("start"),
        router_log_text=lambda: "L1 enabled",
        l1_metrics_text=lambda: "",
    )

    def measure(settings, **_):
        encode_ms = 3 if "measure" in events else 4
        events.append("measure")
        return _wave_result(wave.requests, encode_ms=encode_ms)

    monkeypatch.setattr(bench, "run_prefix_kvhit_wave", measure)
    l1_test._bind_case(case)().test_l1_encode(stack, case, output_dir, bench, wave)

    first_start = [] if warmup else ["stop", "start"]
    assert events == [*first_start, "measure", "stop", "start", "measure"]
    attempts = sorted(path.get_perf_run_dir("l1_encode").rglob("attempt-*.json"))
    comparisons = [
        json.loads(p.read_text(encoding="utf-8"))["baseline_comparison"]
        for p in attempts
    ]
    assert [comparison["passed"] for comparison in comparisons] == [False, True]
    assert bool(list(output_dir.glob("*.json"))) is warmup
