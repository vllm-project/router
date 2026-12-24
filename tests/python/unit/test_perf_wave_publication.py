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
        "VLLM_ROUTER_TOKENIZER",
        "MOCK_VLLM_RS_BIN",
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


def _calibrated_grpc_case():
    """Exercise baseline behavior independently of model calibration data."""
    case = grpc_cases.load_case_file(grpc_cases.CASES_DIR / "rust_grpc.json")
    baseline = BaselineConfig.from_case(
        {
            "retry": 2,
            "baseline_metrics": {
                "wave.summary.ttft_ms.avg": {
                    "baseline": 1200,
                    "direction": "lower",
                    "improvement_pct": 0,
                }
            },
        },
        where="synthetic test baseline",
    )
    return replace(
        case,
        waves=tuple(
            replace(wave, baseline=baseline)
            if wave.hit_rate == 0.99 and wave.concurrency == 16
            else wave
            for wave in case.waves
        ),
    )


@pytest.mark.parametrize("backend", ["rust_grpc", "rust_http", "python_http"])
def test_transport_cases_share_replay_model_without_stale_baselines(backend):
    reference = (
        grpc_cases.CASES_DIR.parents[1]
        / "router_policy/cases/pd_merge_cache_aware.json"
    )
    model = json.loads(reference.read_text(encoding="utf-8"))["runtime"]["model"]
    case = grpc_cases.load_case_file(grpc_cases.CASES_DIR / f"{backend}.json")
    assert case.model == model
    assert not case.baseline.metrics
    assert all(
        wave.baseline is None or not wave.baseline.metrics for wave in case.waves
    )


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
    case = _calibrated_grpc_case()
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
    case = _calibrated_grpc_case()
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


def _calibrated_l1_case():
    """Keep retry tests independent of CPU machine calibration data."""
    case = l1_cases.load_cases()[0]
    baseline = BaselineConfig.from_case(
        {
            "retry": 2,
            "baseline_metrics": {
                "wave.summary.encode_ms.avg": {
                    "baseline": 4,
                    "direction": "lower",
                    "improvement_pct": 0,
                }
            },
        },
        where="synthetic L1 test baseline",
    )
    return replace(
        case, waves=tuple(replace(wave, baseline=baseline) for wave in case.waves)
    )


@pytest.mark.parametrize("case_index", [0, 1], ids=["on", "off"])
def test_l1_pending_fixed_targets_publish_raw_timings_once(monkeypatch, case_index):
    case = l1_cases.load_cases()[case_index]
    assert not case.baseline.metrics
    assert all(w.baseline is None or not w.baseline.metrics for w in case.waves)
    wave = next(w for w in case.waves if w.hit_rate > 0.99 and w.concurrency == 4)
    output_dir = path.get_perf_results_dir("l1_encode") / "pending"
    output_dir.mkdir(parents=True)
    payload = _wave_result(
        wave.requests, encode_ms=100, reuse=0.998 if case.l1_on else 0
    )
    calls = []

    def measure(*args, **kwargs):
        calls.append(kwargs)
        return payload

    stack = SimpleNamespace(
        router_url=ROUTER_URL,
        start=lambda: None,
        router_log_text=lambda: "L1 enabled" if case.l1_on else "",
        l1_metrics_text=lambda: "",
    )
    monkeypatch.setattr(bench, "run_prefix_kvhit_wave", measure)
    l1_test._bind_case(case)().test_l1_encode(stack, case, output_dir, bench, wave)

    assert len(calls) == 1
    result = json.loads(next(output_dir.glob("*.json")).read_text(encoding="utf-8"))
    assert result["wave"]["summary"]["encode_ms"]["avg"] == 100
    assert result["l1_enabled"] is case.l1_on
    assert not {"reference", "relative", "baseline_comparison"} & result.keys()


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

    archive = next(path.get_perf_run_dir("l1_encode").rglob("attempt-1.json"))
    assert json.loads(archive.read_text(encoding="utf-8")) == payload
    assert not list(output_dir.glob("*.json"))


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
    case = _calibrated_l1_case()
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

    archive = next(path.get_perf_run_dir("l1_encode").rglob("attempt-1.json"))
    archived = json.loads(archive.read_text(encoding="utf-8"))
    assert archived["wave"] == payload["wave"]
    assert archived["backend"] == "cpu_mock"
    assert archived["worker_backend"] == "mock_grpc"
    assert archived["l1_enabled"] is True
    assert archived["tokenizer_source"] == case.model
    assert ("baseline_comparison" in archived) is comparable
    assert bool(list(output_dir.glob("*.json"))) is comparable
    if comparable:
        published = json.loads(
            next(output_dir.glob("*.json")).read_text(encoding="utf-8")
        )
        assert published["backend"] == "cpu_mock"
        assert published["tokenizer_dir"] == archived["tokenizer_dir"]


@pytest.mark.parametrize("warmup", [True, False], ids=["nightly", "cold-baseline"])
def test_l1_retry_starts_fresh_stack(monkeypatch, warmup):
    case = _calibrated_l1_case()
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
    attempts = sorted(path.get_perf_run_dir("l1_encode").rglob("attempt-*.json"))
    comparisons = [
        json.loads(p.read_text(encoding="utf-8"))["baseline_comparison"]
        for p in attempts
    ]
    assert [comparison["passed"] for comparison in comparisons] == [False, True]
    assert bool(list(output_dir.glob("*.json"))) is warmup


def test_l1_next_wave_recovers_after_retry_start_fails(monkeypatch):
    case = _calibrated_l1_case()
    waves = [w for w in case.waves if w.hit_rate == 0.30 and w.concurrency in (4, 16)]
    output_dir = path.get_perf_results_dir("l1_encode") / "on"
    output_dir.mkdir(parents=True)
    stack = L1Stack(case, case.model)
    stack.tokenizer_dir = case.baseline_model
    stack.tokenizer_source = case.baseline_model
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
    assert [p.name for p in output_dir.glob("*.json")] == ["hit0.30_c16_r32.json"]
