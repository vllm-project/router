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


@pytest.mark.parametrize("failure", ["disk", "serialization"])
@pytest.mark.parametrize("primary_failure", [False, True])
def test_archive_failure_preserves_primary_error(
    tmp_path, monkeypatch, capsys, failure, primary_failure
):
    output = tmp_path / "results"
    monkeypatch.setattr(baseline, "get_perf_results_dir", lambda _: output)
    target = output / "case/wave.json"
    if failure == "disk":
        original = type(target).write_text

        def write(path, *args, **kwargs):
            if path.parent == target.parent:
                raise OSError("disk unavailable")
            return original(path, *args, **kwargs)

        monkeypatch.setattr(type(target), "write_text", write)
    payload = {"metric": object() if failure == "serialization" else 100}
    primary = BaselineRegression(1, 1, ["threshold failure"])
    expected = (
        BaselineRegression
        if primary_failure
        else TypeError
        if failure == "serialization"
        else OSError
    )
    with pytest.raises(expected) as raised:
        with baseline.BaselineAttempt(1, 1, ()).archive_wave(
            payload,
            suite="grpc",
            results_dir=output / "case",
            wave_id="wave",
        ):
            if primary_failure:
                raise primary
    if primary_failure:
        assert raised.value is primary
        assert "Could not save performance result" in capsys.readouterr().err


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
    monkeypatch.setattr(baseline, "get_perf_results_dir", lambda suite: output)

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
            (
                output / "case" / ("wave.json" if number == 1 else "wave-retry-1.json")
            ).read_text(encoding="utf-8")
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


def test_null_baseline_keeps_metric_inactive_until_filled():
    metric = {"baseline": None, "direction": "lower", "improvement_pct": 0}
    case = {"baseline_metrics": {"ttft_ms.p50": metric}}

    pending = BaselineConfig.from_case(case, where="case.json")
    assert run_with_baseline(pending, lambda attempt: attempt.max_attempts) == 1
    assert pending.metrics == ()

    metric["baseline"] = 100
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


@pytest.mark.parametrize("existing", [False, True])
def test_interrupted_result_write_does_not_publish_partial_json(
    tmp_path,
    monkeypatch,
    existing,
):
    output = tmp_path / "results"
    monkeypatch.setattr(baseline, "get_perf_results_dir", lambda _: output)
    target = output / "wave.json"
    if existing:
        output.mkdir()
        target.write_text('{"previous": true}', encoding="utf-8")
    write_text = type(target).write_text
    interrupted = []

    def write(path, text, *args, **kwargs):
        if not interrupted:
            interrupted.append(path)
            write_text(path, text[:8], *args, **kwargs)
            raise OSError("interrupted after partial write")
        return write_text(path, text, *args, **kwargs)

    monkeypatch.setattr(type(target), "write_text", write)
    config = BaselineConfig.from_case(
        {
            "retry": 1,
            "baseline_metrics": {
                "metric": {
                    "baseline": 100,
                    "direction": "lower",
                    "improvement_pct": 0,
                }
            },
        },
        where="case.json",
    )

    def measure(attempt):
        result = {"metric": 101 if attempt.number == 1 else 99}
        with attempt.archive_wave(
            result, suite="grpc", results_dir=output, wave_id="wave"
        ):
            attempt.check(result)

    run_with_baseline(config, measure)
    reports = {
        p.name: json.loads(p.read_text(encoding="utf-8")) for p in output.glob("*.json")
    }
    assert reports["wave-retry-1.json"]["ok"] is True
    if existing:
        assert reports["wave.json"] == {"previous": True}
    else:
        assert "wave.json" not in reports
    assert not list(output.glob("*.tmp"))
