"""CPU checks for performance baseline comparisons and attempt artifacts."""

import json

import pytest

from benches.backend.bench_prefix_kvhit import wave_result_id
from tests.python.e2e.perf import baseline
from tests.python.e2e.perf.baseline import (
    BaselineConfig,
    BaselineRegression,
    run_with_baseline,
)
from tests.python.e2e.perf.waves import parse_waves

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


@pytest.mark.parametrize("passes_on_retry", [True, False])
def test_all_metrics_must_exceed_their_targets_in_one_attempt(
    tmp_path, monkeypatch, passes_on_retry
):
    config = BaselineConfig.from_case(
        {
            "retry": 1,
            "baseline_metrics": {
                "latency": {
                    "baseline": 100,
                    "direction": "lower",
                    "improvement_pct": 5,
                },
                "cache.hit_rate": {
                    "baseline": 0.5,
                    "direction": "higher",
                    "improvement_pct": 20,
                },
            },
        },
        where="case.json",
    )
    output = tmp_path / "results" / "grpc"
    runs = tmp_path / "run" / "grpc"
    monkeypatch.setattr(baseline, "get_perf_results_dir", lambda suite: output)
    monkeypatch.setattr(baseline, "get_perf_run_dir", lambda suite: runs)

    def measure(attempt):
        if attempt.number == 1:
            result = {"latency": 95, "cache": {"hit_rate": 0.61}}
        else:
            result = {
                "latency": 94,
                "cache": {"hit_rate": 0.61 if passes_on_retry else 0.6},
            }
        with attempt.archive_wave(
            result, suite="grpc", results_dir=output / "case", wave_id="wave"
        ):
            attempt.check(result)
        return result

    if passes_on_retry:
        result = run_with_baseline(config, measure)
        assert result["baseline_comparison"]["passed"] is True
    else:
        with pytest.raises(
            BaselineRegression, match="Attempt 2/2 missed performance targets"
        ):
            run_with_baseline(config, measure)

    first, second = [
        json.loads(
            (runs / "case" / "wave" / f"attempt-{number}.json").read_text(
                encoding="utf-8"
            )
        )["baseline_comparison"]
        for number in (1, 2)
    ]
    assert first["attempt"] == 1 and first["passed"] is False
    assert first["metrics"]["latency"]["actual_improvement_pct"] == 5
    assert first["metrics"]["latency"]["passed"] is False
    assert first["metrics"]["cache.hit_rate"]["passed"] is True
    assert second["attempt"] == 2 and second["passed"] is passes_on_retry
    assert second["metrics"]["latency"]["passed"] is True
    assert second["metrics"]["cache.hit_rate"]["passed"] is passes_on_retry


def test_empty_metric_settings_run_once():
    config = BaselineConfig.from_case(
        {"retry": 2, "baseline_metrics": {}}, where="case.json"
    )

    def measure(attempt):
        assert attempt.number == attempt.max_attempts == 1
        result = {}
        attempt.check(result)
        return result

    assert run_with_baseline(config, measure) == {}


@pytest.mark.parametrize("improvement", [0, None])
def test_null_baseline_keeps_metric_inactive_until_filled(improvement):
    metric = {"baseline": None, "direction": "lower", "improvement_pct": improvement}
    case = {"baseline_metrics": {"ttft_ms.p50": metric}}

    pending = BaselineConfig.from_case(case, where="case.json")
    assert run_with_baseline(pending, lambda attempt: attempt.max_attempts) == 1
    assert pending.metrics == ()

    metric["baseline"] = 100
    metric["improvement_pct"] = 0
    case["baseline_metrics"]["e2e_ms.p50"] = {**metric, "baseline": None}
    config = BaselineConfig.from_case(case, where="case.json")

    def measure(attempt):
        result = {"ttft_ms": {"p50": 95}}
        attempt.check(result)
        return result["baseline_comparison"]["metrics"]

    assert list(run_with_baseline(config, measure)) == ["ttft_ms.p50"]


@pytest.mark.parametrize(
    "overrides,field",
    [
        ({"direction": "sideways"}, "direction"),
        ({"allow_equal": 1}, "allow_equal"),
    ],
)
def test_pending_targets_still_validate_metric_settings(overrides, field):
    metric = {
        "baseline": None,
        "direction": "lower",
        "improvement_pct": None,
        **overrides,
    }
    with pytest.raises(ValueError, match=field):
        BaselineConfig.from_case(
            {"baseline_metrics": {"latency": metric}}, where="case.json"
        )


def test_pending_baseline_requires_explicit_improvement_field():
    with pytest.raises(ValueError, match="improvement_pct"):
        BaselineConfig.from_case(
            {"baseline_metrics": {"latency": {"baseline": None, "direction": "lower"}}},
            where="case.json",
        )


@pytest.mark.parametrize(
    "overrides,field",
    [
        ({"baseline": 0}, "baseline"),
        ({"baseline": ""}, "baseline"),
        ({"direction": "sideways"}, "direction"),
        ({"improvement_pct": None}, "improvement_pct"),
        ({"improvement_pct": float("inf")}, "improvement_pct"),
        ({"improvement_pct": 100}, "improvement_pct"),
        ({"direction": "higher", "improvement_pct": -101}, "improvement_pct"),
        ({"allow_equal": 1}, "allow_equal"),
    ],
)
def test_invalid_metric_settings(overrides, field):
    metric = {"baseline": 1, "direction": "lower", "improvement_pct": 0, **overrides}
    with pytest.raises(ValueError, match=rf"baseline_metrics\['latency'\]\.{field}"):
        BaselineConfig.from_case(
            {"baseline_metrics": {"latency": metric}}, where="case.json"
        )


def test_functional_failure_does_not_retry():
    config = BaselineConfig.from_case(
        {
            "retry": 2,
            "baseline_metrics": {
                "latency": {"baseline": 1, "direction": "lower", "improvement_pct": 0},
            },
        },
        where="case.json",
    )
    attempts = []

    def measure(attempt):
        attempts.append(attempt.number)
        raise AssertionError("request failed")

    with pytest.raises(AssertionError, match="request failed"):
        run_with_baseline(config, measure)
    assert attempts == [1]


def test_explicit_waves_keep_their_own_baselines():
    load = {"hit_rate": 0.99, "concurrency": 4, "requests": 8}
    waves = parse_waves(
        {
            "waves": [
                {
                    **load,
                    "baseline_metrics": {
                        "latency": {
                            "baseline": 100,
                            "direction": "lower",
                            "improvement_pct": 15,
                        },
                    },
                },
                {**load, "hit_rate": 0},
                {**load, "concurrency": 8, "requests": 16},
            ],
        },
        retry=2,
        where="case.json",
        artifact_id=wave_result_id,
    )

    assert [(w.hit_rate, w.concurrency, w.requests) for w in waves] == [
        (0.99, 4, 8),
        (0, 4, 8),
        (0.99, 8, 16),
    ]
    assert waves[0].baseline is not None
    assert waves[0].baseline.retry == 2
    assert waves[0].baseline.metrics[0].baseline == 100
    assert waves[1].baseline is waves[2].baseline is None


def test_negative_improvement_allows_a_bounded_regression():
    config = BaselineConfig.from_case(
        {
            "retry": 0,
            "baseline_metrics": {
                "latency": {
                    "baseline": 100,
                    "direction": "lower",
                    "improvement_pct": -5,
                },
            },
        },
        where="case.json",
    )

    run_with_baseline(config, lambda attempt: attempt.check({"latency": 104.99}))
    with pytest.raises(BaselineRegression, match="requires more than -5%"):
        run_with_baseline(config, lambda attempt: attempt.check({"latency": 105}))


def test_allow_equal_accepts_a_regression_at_the_limit():
    metric = {
        "baseline": 100,
        "direction": "lower",
        "improvement_pct": -5,
        "allow_equal": True,
    }
    config = BaselineConfig.from_case(
        {"retry": 0, "baseline_metrics": {"latency": metric}},
        where="case.json",
    )

    run_with_baseline(config, lambda attempt: attempt.check({"latency": 104.99}))
    run_with_baseline(config, lambda attempt: attempt.check({"latency": 105}))
    with pytest.raises(BaselineRegression, match="requires at least -5%"):
        run_with_baseline(config, lambda attempt: attempt.check({"latency": 105.01}))


def test_higher_metric_at_minus_100_percent_still_rejects_zero():
    config = BaselineConfig.from_case(
        {
            "retry": 0,
            "baseline_metrics": {
                "throughput": {
                    "baseline": 100,
                    "direction": "higher",
                    "improvement_pct": -100,
                },
            },
        },
        where="case.json",
    )

    run_with_baseline(config, lambda attempt: attempt.check({"throughput": 1}))
    with pytest.raises(BaselineRegression, match="requires more than -100%"):
        run_with_baseline(config, lambda attempt: attempt.check({"throughput": 0}))
