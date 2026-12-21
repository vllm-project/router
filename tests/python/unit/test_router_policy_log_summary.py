"""CPU checks for the public calibration and publication APIs."""

import json
import shutil
import sys
from functools import partial
from types import SimpleNamespace

import pytest

from tests.python.e2e.perf.baseline import (
    BaselineAttempt,
    BaselineConfig,
    BaselineRegression,
    run_with_baseline,
)
from tests.python.e2e.perf.router_policy import case_loader, log_summary
from tests.python.e2e.perf.router_policy.data.extract_agentx_ci import WINDOWS
from tests.python.e2e.perf.router_policy.test_router_policy_scenarios import (
    validate_replay,
)

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


def accepted_replay(result_dir, rows, *, task_num):
    """Stub an accepted validation result to isolate summary behavior."""
    return {"errors": []}


def _assert_failed_result(run):
    files = list((run.out / "published").rglob("*.json"))
    assert len(files) == 1
    assert json.loads(files[0].read_text(encoding="utf-8"))["ok"] is False
    assert json.loads(files[0].read_text(encoding="utf-8")) == json.loads(
        (run.out / "calibration.json").read_text(encoding="utf-8")
    )


def _summary_stats(summary):
    (line,) = [line for line in summary.splitlines() if line.startswith("STATS ")]
    return json.loads(line.removeprefix("STATS "))


@pytest.mark.parametrize("comparison", [None, [], "legacy"])
@pytest.mark.parametrize("attempt", [None, 2])
def test_legacy_comparison_does_not_mask_explicit_attempt(
    calibration_run, comparison, attempt
):
    run = calibration_run
    stats = dict(
        ok=True,
        scenario=run.case.scenario,
        router_policy=run.case.policy,
        concurrency=run.case.concurrency,
        task_num=run.case.task_num,
        baseline_comparison=comparison,
    )
    if attempt is not None:
        stats["attempt"] = attempt
    (run.out / "calibration.json").write_text(json.dumps(stats), encoding="utf-8")
    log_summary.emit_run_summary(run, stats, replay_rc=0, stalled=False)
    expected = case_loader.router_policy_result_path(
        run.case.scenario,
        run.case.concurrency,
        run.case.task_num,
        "unit_test",
        retry=(attempt or 1) - 1,
    )
    assert json.loads(expected.read_text(encoding="utf-8")) == stats


def _write_replay_artifacts(tmp_path, source_keys, sampled_sources, dependencies=None):
    sessions = [
        {
            "source_session_id": source,
            "replayable": True,
            "requests": [{"replay_kind": "request", "key": key} for key in keys],
        }
        for source, keys in source_keys.items()
    ]
    tasks = [
        {
            "runtime_session_id": f"task-{task}",
            "source_session_id": source,
            "requests": [
                {
                    "node_type": "request",
                    "source_key": key,
                    "runtime_request_id": f"task-{task}-{key}",
                    **(dependencies or {}).get(key, {}),
                }
                for key in source_keys[source]
            ],
        }
        for task, source in enumerate(sampled_sources)
    ]
    (tmp_path / "replay-source-analysis.json").write_text(
        json.dumps({"sessions": sessions}), encoding="utf-8"
    )
    (tmp_path / "replay-plan.json").write_text(
        json.dumps({"tasks": tasks}), encoding="utf-8"
    )
    return [
        {
            "session_id": task["runtime_session_id"],
            "request_id": node["runtime_request_id"],
        }
        for task in tasks
        for node in task["requests"]
    ]


@pytest.mark.parametrize(
    "sampled_sources,row_count,error",
    [
        ((0, 1, 2, 3, 4, 5, 6, 7), 24, None),
        ((0, 1, 2, 3, 4, 5, 6, 7), 23, "request count mismatch: expected 24, got 23"),
        ((0, 1, 2, 3, 4, 5, 6, 6), 24, "complete source cycle"),
    ],
    ids=["complete", "missing-row", "unbalanced-sources"],
)
def test_pinned_agentx_replay_requires_each_source_session_once(
    tmp_path, sampled_sources, row_count, error
):
    source_keys = {f"s{s}": [f"s{s}-r{r}" for r in range(3)] for s in range(8)}
    rows = _write_replay_artifacts(
        tmp_path, source_keys, [f"s{source}" for source in sampled_sources]
    )
    checks = validate_replay(
        tmp_path,
        rows[:row_count],
        task_num=8,
        expected_inventory=(8, 24),
    )
    assert checks["expected_source_sessions"] == 8
    assert checks["expected_requests"] == 24
    if error is None:
        assert not checks["errors"]
    else:
        assert any(error in message for message in checks["errors"])


@pytest.mark.parametrize(
    "change,error",
    [
        (None, None),
        ("mix-waves", "planned session waves differ"),
        ("send_after", "planned AgentX fork differs"),
        ("context_after", "planned AgentX fork differs"),
    ],
)
def test_pinned_agentx_replay_checks_waves_and_forks(tmp_path, change, error):
    sources = [f"agentx-{source}" for source in WINDOWS]
    expected_waves = (frozenset(sources[:8]), frozenset(sources[8:]))
    source_keys = {source: ["r0", "r1"] for source in sources}
    dependencies = {}
    for source in (sources[0], sources[8]):
        prime = f"{source}-00000000-00000000"
        left = f"{source}-00000000-00000001"
        right = f"{source}-00000001-00000000"
        source_keys[source] = [prime, left, right]
        dependencies[left] = {"send_after": prime}
        dependencies[right] = {"send_after": prime}
    if change == "mix-waves":
        sources[7], sources[8] = sources[8], sources[7]
    elif change is not None:
        _, left, right = source_keys[sources[8]]
        dependencies[right][change] = left
    rows = _write_replay_artifacts(tmp_path, source_keys, sources, dependencies)

    checks = validate_replay(
        tmp_path,
        rows,
        task_num=16,
        expected_inventory=(16, 34),
        expected_waves=expected_waves,
    )
    assert checks["observed_requests"] == checks["distinct_request_ids"] == 34
    if error is not None:
        assert any(error in message for message in checks["errors"])
    else:
        assert not checks["errors"]


def test_calibration_counts_filtered_samples(tmp_path, monkeypatch):
    rows = [
        dict(
            status="success",
            ttft_seconds=0.1,
            latency_seconds=0.5,
            output_tokens=3,
            duration_seconds=1.0,
        ),
        dict(
            status="success",
            ttft_seconds=0.2,
            latency_seconds=0.8,
            output_tokens=1,
            duration_seconds=2.0,
        ),
        dict(status="success", latency_seconds=0.9, output_tokens=3),
    ]
    result = tmp_path / "result"
    result.mkdir()
    for i, row in enumerate(rows):
        row.update(
            request_id=f"request-{i}-0", session_id=f"session-{i}", input_tokens=12
        )
    (result / "requests.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )
    (result / "summary.json").write_text(
        json.dumps(
            {
                "tasks": {
                    "duration_seconds": {
                        "n": 2,
                        "mean": 1.5,
                        "p50": 1.5,
                        "p95": 1.95,
                        "p99": 1.99,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    case = SimpleNamespace(
        policy="kv_aware",
        scenario="pd_disagg_kv_aware",
        prefill_count=2,
        concurrency=8,
        task_num=3,
        worker_count=0,
    )
    run = SimpleNamespace(case=case, out=tmp_path)
    # No workers/dashboard publication: verify the actual serialized calibration.
    monkeypatch.setattr(log_summary, "emit_run_summary", lambda *args, **kwargs: None)
    log_summary.write_calibration(
        run,
        replay_validator=accepted_replay,
        result_dir=result,
        replay_rc=0,
        wall_seconds=3,
        stalled=False,
    )
    stats = json.loads((tmp_path / "calibration.json").read_text(encoding="utf-8"))
    assert stats["router_policy"] == stats["arm"] == "kv_aware"
    assert stats["scenario"] == "pd_disagg_kv_aware"
    assert stats["topology"] == "pd_disaggregated"
    assert stats["success"] == 3
    assert stats["ttft_s"]["n"] == 2
    assert stats["tpot_ms"]["n"] == 1
    assert stats["jct_s"]["n"] == 2
    assert stats["ttft_s"]["mean"] == pytest.approx(0.15)
    assert stats["tpot_ms"]["mean"] == pytest.approx(200)
    assert stats["jct_s"]["mean"] == pytest.approx(1.5)
    assert stats["latency_coverage"] == {
        "ttft_s": {"expected": 3, "actual": 2},
        "tpot_ms": {"expected": 2, "actual": 1},
    }
    assert stats["incomplete_latency_metrics"] == ["ttft_s", "tpot_ms"]


def test_empty_samples(calibration_run):
    run = calibration_run
    (run.out / "result/summary.json").unlink()
    with pytest.raises(SystemExit, match="1"):
        log_summary.write_calibration(
            run,
            replay_validator=accepted_replay,
            result_dir=run.out / "result",
            replay_rc=0,
            wall_seconds=1,
            stalled=False,
        )
    stats = json.loads((run.out / "calibration.json").read_text(encoding="utf-8"))
    expected = {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None}
    assert stats["ttft_s"] == {**expected, "p90": None, "max": None}
    assert stats["tpot_ms"] == expected
    assert stats["jct_s"] == expected


@pytest.mark.parametrize(
    "metadata,expected", [({"n": 7}, 7), ({"count": 5}, 5), ({}, None)]
)
def test_precomputed_jct_count(prefill_run, metadata, expected):
    run = prefill_run
    result = run.out / "result"
    duration = {"mean": 1.5, "p50": 1.4, "p95": 2.0, "p99": 2.1, **metadata}
    (result / "summary.json").write_text(
        json.dumps({"tasks": {"duration_seconds": duration}}), encoding="utf-8"
    )
    assert _calibrate_prefill(run)["jct_s"] == {
        "n": expected,
        "mean": 1.5,
        "p50": 1.4,
        "p95": 2.0,
        "p99": 2.1,
    }


@pytest.fixture
def calibration_run(tmp_path, monkeypatch):
    monkeypatch.setattr(case_loader, "PERF_RESULTS_DIR", tmp_path / "published")
    monkeypatch.setenv(case_loader.RUN_SUFFIX_ENV, "unit_test")
    (tmp_path / "result").mkdir()
    (tmp_path / "result/summary.json").write_text(
        json.dumps(
            {
                "tasks": {
                    "duration_seconds": {
                        "n": 1,
                        "mean": 1.0,
                        "p50": 1.0,
                        "p95": 1.0,
                        "p99": 1.0,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "after").mkdir()
    (tmp_path / "after/router.prom").write_text(
        'vllm_router_kv_placement_lookups_total{result="miss"} 1\n'
        'vllm_router_prefix_routing_decisions_total{policy="kv_aware",stage="regular",outcome="sticky_hit"} 1\n',
        encoding="utf-8",
    )
    case = SimpleNamespace(
        policy="kv_aware",
        scenario="pd_disagg_kv_aware",
        prefill_count=2,
        concurrency=16,
        task_num=1,
        worker_count=0,
    )
    return SimpleNamespace(case=case, out=tmp_path)


@pytest.mark.parametrize("passes_on_retry", [True, False])
def test_baseline_retry_retains_each_calibration_without_overwriting(
    calibration_run, passes_on_retry, capsys
):
    run = calibration_run
    config = BaselineConfig.from_case(
        {
            "retry": 1,
            "baseline_metrics": {
                "ttft_s.p50": {
                    "baseline": 1,
                    "direction": "lower",
                    "improvement_pct": 10,
                },
            },
        },
        where="case.json",
    )
    published = case_loader.router_policy_result_path(
        run.case.scenario, run.case.concurrency, run.case.task_num, "unit_test"
    )
    attempts = []

    def measure(attempt):
        current = case_loader.router_policy_result_path(
            run.case.scenario,
            run.case.concurrency,
            run.case.task_num,
            "unit_test",
            retry=attempt.number - 1,
        )
        assert not current.exists()
        attempts.append(attempt.number)
        ttft = 0.89 if passes_on_retry and attempt.number == 2 else 0.9
        out = run.out / f"attempt-{attempt.number}"
        result = out / "result"
        shutil.copytree(run.out / "result", result)
        shutil.copytree(run.out / "after", out / "after")
        (result / "requests.jsonl").write_text(
            json.dumps(
                dict(
                    status="success",
                    ttft_seconds=ttft,
                    latency_seconds=2,
                    input_tokens=12,
                    output_tokens=3,
                )
            )
            + "\n",
            encoding="utf-8",
        )
        log_summary.write_calibration(
            SimpleNamespace(case=run.case, out=out),
            replay_validator=accepted_replay,
            result_dir=result,
            replay_rc=0,
            wall_seconds=1,
            stalled=False,
            baseline=attempt,
        )

    if passes_on_retry:
        run_with_baseline(config, measure)
        stats = json.loads(
            published.with_stem(published.stem + "-retry-1").read_text(encoding="utf-8")
        )
        assert stats["ttft_s"]["p50"] == 0.89
        assert stats["baseline_comparison"]["passed"] is True
    else:
        with pytest.raises(BaselineRegression, match="requires more than 10%"):
            run_with_baseline(config, measure)
    assert json.loads(published.read_text(encoding="utf-8"))["ok"] is False
    assert len(list(published.parent.glob("*.json"))) == 2
    second = published.with_stem(published.stem + "-retry-1")
    assert json.loads(second.read_text(encoding="utf-8"))["ok"] is passes_on_retry
    assert attempts == [1, 2]
    summaries = capsys.readouterr().out.split("--- cell summary ---")[1:]
    for number, report, summary in zip(
        attempts, (published, second), summaries, strict=True
    ):
        calibration = run.out / f"attempt-{number}" / "calibration.json"
        stats = json.loads(calibration.read_text(encoding="utf-8"))
        assert stats["ok"] is (passes_on_retry and number == 2)
        assert stats["diagnostic_only"] is False
        assert stats["baseline_comparison"]["attempt"] == number
        assert f"results_json: {report.resolve()}" in summary
        assert _summary_stats(summary) == stats
        if not stats["ok"]:
            assert (
                f"DIAGNOSTIC Attempt {number}/2 missed performance targets" in summary
            )


@pytest.mark.parametrize("fault", ["snapshot", "replay", "coverage"])
def test_non_threshold_retry_failure_retains_the_initial_report(calibration_run, fault):
    run = calibration_run
    config = BaselineConfig.from_case(
        {
            "retry": 1,
            "baseline_metrics": {
                "ttft_s.p50": {
                    "baseline": 1,
                    "direction": "lower",
                    "improvement_pct": 10,
                }
            },
        },
        where="case.json",
    )
    initial = case_loader.router_policy_result_path(
        run.case.scenario, run.case.concurrency, run.case.task_num, "unit_test"
    )
    original = []

    def measure(attempt):
        out = run.out / f"attempt-{attempt.number}"
        result = out / "result"
        shutil.copytree(run.out / "result", result)
        shutil.copytree(run.out / "after", out / "after")
        row = dict(
            status="success",
            ttft_seconds=0.9 if attempt.number == 1 else 0.1,
            latency_seconds=2,
            input_tokens=12,
            output_tokens=3,
        )
        if attempt.number == 2 and fault == "coverage":
            row.pop("ttft_seconds")
        (result / "requests.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        try:
            log_summary.write_calibration(
                SimpleNamespace(case=run.case, out=out),
                replay_validator=accepted_replay,
                result_dir=result,
                replay_rc=1 if attempt.number == 2 and fault == "replay" else 0,
                wall_seconds=1,
                stalled=False,
                baseline=attempt,
                snapshot_errors=["snapshot failed"]
                if attempt.number == 2 and fault == "snapshot"
                else [],
            )
        except BaselineRegression:
            original.append(initial.read_bytes())
            raise

    with pytest.raises(SystemExit, match="1"):
        run_with_baseline(config, measure)
    retry = initial.with_stem(initial.stem + "-retry-1")
    assert initial.read_bytes() == original[0]
    assert len(list(initial.parent.glob("*.json"))) == 2
    first = json.loads(initial.read_text(encoding="utf-8"))
    second = json.loads(retry.read_text(encoding="utf-8"))
    assert first["attempt"] == 1 and first["ok"] is False
    assert second["attempt"] == 2 and second["ok"] is False
    assert "baseline_comparison" not in second


@pytest.mark.parametrize("prefill_count", [0, 2], ids=["pd_merge", "pd_disagg"])
@pytest.mark.parametrize(
    "missing,expected",
    [
        ("ttft", ["ttft_s", "tpot_ms"]),
        ("tpot", ["tpot_ms"]),
        ("jct", ["jct_s"]),
        ("empty", ["ttft_s", "tpot_ms", "jct_s"]),
        ("nonfinite", ["ttft_s", "tpot_ms"]),
    ],
)
def test_invalid_measurements_fail_before_publication(
    calibration_run, prefill_count, missing, expected, capsys
):
    run = calibration_run
    run.case.prefill_count = prefill_count
    prefix = "pd_disagg" if prefill_count else "pd_merge"
    run.case.scenario = f"{prefix}_kv_aware"
    row = dict(
        request_id="request-0-0",
        session_id="session-0",
        status="success",
        ttft_seconds=0.1,
        latency_seconds=0.5,
        input_tokens=12,
        output_tokens=3,
        duration_seconds=1.0,
    )
    if missing == "ttft":
        del row["ttft_seconds"]
    elif missing == "tpot":
        row["output_tokens"] = 1
    elif missing == "jct":
        del row["duration_seconds"]
    elif missing == "nonfinite":
        row["ttft_seconds"] = float("nan")
    contents = "" if missing == "empty" else json.dumps(row) + "\n"
    result = run.out / "result"
    (result / "requests.jsonl").write_text(contents, encoding="utf-8")
    if missing in {"jct", "empty"}:
        (result / "summary.json").write_text("{}\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="1"):
        log_summary.write_calibration(
            run,
            replay_validator=accepted_replay,
            result_dir=result,
            replay_rc=0,
            wall_seconds=1,
            stalled=False,
        )

    stats = json.loads((run.out / "calibration.json").read_text(encoding="utf-8"))
    assert stats["ok"] is False
    assert stats["requests"] == stats["success"] == (0 if missing == "empty" else 1)
    assert stats["scenario"] == run.case.scenario
    assert stats["topology"] == ("pd_disaggregated" if prefill_count else "pd_merged")
    assert stats["missing_latency_metrics"] == expected
    assert (
        "DIAGNOSTIC missing latency measurements: " + ", ".join(expected)
        in capsys.readouterr().out
    )
    _assert_failed_result(run)


@pytest.mark.parametrize("replay_rc", [0, 42])
def test_failure_summary_prints_all_applicable_diagnostics(
    calibration_run, replay_rc, capsys
):
    run = calibration_run
    stats = dict(
        ok=False,
        scenario=run.case.scenario,
        router_policy=run.case.policy,
        concurrency=run.case.concurrency,
        task_num=run.case.task_num,
        success=0,
        requests=28,
        missing_latency_metrics=["ttft_s", "tpot_ms", "jct_s"],
        incomplete_latency_metrics=["ttft_s"],
        latency_coverage={"ttft_s": {"actual": 0, "expected": 28}},
        replay_validation={"errors": ["request count mismatch: expected 28, got 0"]},
        router_policy_checks={"errors": ["zero KV placement lookups"]},
        snapshot_errors=["metrics snapshot failed for router: 503"],
    )
    (run.out / "calibration.json").write_text(json.dumps(stats), encoding="utf-8")
    with pytest.raises(SystemExit, match="1"):
        log_summary.emit_run_summary(run, stats, replay_rc=replay_rc, stalled=True)
    diagnostics = [
        line
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("DIAGNOSTIC ")
    ]
    for reason in (
        "missing latency measurements: ttft_s, tpot_ms, jct_s",
        "incomplete latency measurements: ttft_s=0/28",
        "replay completeness: request count mismatch: expected 28, got 0",
        "zero KV placement lookups",
        "metrics snapshot failed for router: 503",
        "stalled or non-success rows in requests.jsonl",
    ):
        assert f"DIAGNOSTIC {reason}" in diagnostics
    if replay_rc:
        assert "DIAGNOSTIC replay failed (exit 42)" in diagnostics
    _assert_failed_result(run)


@pytest.mark.parametrize(
    "prefill_count,task_num,request_count",
    [(0, 8, 28), (2, 6, 36)],
    ids=["pd_merge", "pd_disagg"],
)
@pytest.mark.parametrize("missing_field", ["ttft_seconds", "latency_seconds"])
def test_incomplete_timing_coverage_blocks_publication(
    calibration_run,
    prefill_count,
    task_num,
    request_count,
    missing_field,
    capsys,
):
    run = calibration_run
    run.case.prefill_count = prefill_count
    run.case.task_num = run.case.concurrency = task_num
    run.case.policy = "cache_aware"
    prefix = "pd_disagg" if prefill_count else "pd_merge"
    run.case.scenario = f"{prefix}_cache_aware"
    rows = []
    for index in range(request_count):
        row = dict(
            request_id=f"request-{index}",
            session_id=f"session-{index % task_num}",
            status="success",
            ttft_seconds=0.1,
            latency_seconds=0.5,
            input_tokens=12,
            output_tokens=3,
            duration_seconds=1.0,
        )
        if index:
            row[missing_field] = None
        rows.append(row)
    (run.out / "result/requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    with pytest.raises(SystemExit, match="1"):
        log_summary.write_calibration(
            run,
            replay_validator=accepted_replay,
            result_dir=run.out / "result",
            replay_rc=0,
            wall_seconds=1,
            stalled=False,
        )

    stats = json.loads((run.out / "calibration.json").read_text(encoding="utf-8"))
    assert stats["ok"] is False
    assert stats["requests"] == stats["success"] == request_count
    assert stats["latency_coverage"] == {
        "ttft_s": {"expected": request_count, "actual": 1},
        "tpot_ms": {"expected": request_count, "actual": 1},
    }
    assert stats["ttft_s"]["n"] == 1
    assert stats["tpot_ms"]["n"] == 1
    assert "tpot_ms" in stats["incomplete_latency_metrics"]
    assert "missing_latency_metrics" not in stats
    assert f"tpot_ms=1/{request_count}" in capsys.readouterr().out
    _assert_failed_result(run)


@pytest.mark.parametrize("prefill_count", [0, 2], ids=["pd_merge", "pd_disagg"])
@pytest.mark.parametrize(
    "field,value",
    [
        ("ttft_seconds", float("nan")),
        ("latency_seconds", float("inf")),
        ("ttft_seconds", -0.1),
        ("latency_seconds", 0.01),
        ("ttft_seconds", True),
        ("latency_seconds", "invalid"),
    ],
    ids=["nan", "infinity", "negative", "latency_before_ttft", "boolean", "text"],
)
def test_invalid_timing_samples_cannot_satisfy_coverage(
    calibration_run, prefill_count, field, value
):
    run = calibration_run
    run.case.prefill_count = prefill_count
    run.case.policy = "cache_aware"
    prefix = "pd_disagg" if prefill_count else "pd_merge"
    run.case.scenario = f"{prefix}_cache_aware"
    rows = [
        dict(
            request_id=f"request-{index}",
            session_id="session-0",
            status="success",
            ttft_seconds=0.1,
            latency_seconds=0.5,
            input_tokens=12,
            output_tokens=3,
            duration_seconds=1.0,
        )
        for index in range(3)
    ]
    rows[-1][field] = value
    (run.out / "result/requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    with pytest.raises(SystemExit, match="1"):
        log_summary.write_calibration(
            run,
            replay_validator=accepted_replay,
            result_dir=run.out / "result",
            replay_rc=0,
            wall_seconds=1,
            stalled=False,
        )

    stats = json.loads((run.out / "calibration.json").read_text(encoding="utf-8"))
    assert stats["requests"] == stats["success"] == 3
    assert stats["latency_coverage"]["tpot_ms"] == {"expected": 3, "actual": 2}
    assert stats["tpot_ms"]["n"] == 2
    _assert_failed_result(run)


@pytest.mark.parametrize("prefill_count", [0, 2], ids=["pd_merge", "pd_disagg"])
@pytest.mark.parametrize("include_failed", [False, True])
def test_coverage_counts_eligible_successes_and_publishes_complete_metrics(
    calibration_run, prefill_count, include_failed
):
    run = calibration_run
    run.case.prefill_count = prefill_count
    run.case.policy = "cache_aware"
    prefix = "pd_disagg" if prefill_count else "pd_merge"
    run.case.scenario = f"{prefix}_cache_aware"
    rows = [
        dict(
            request_id=f"request-{index}",
            session_id="session-0",
            status="success",
            ttft_seconds=0.0,
            latency_seconds=None if output <= 1 else 0.0,
            input_tokens=0,
            output_tokens=output,
            duration_seconds=1.0,
        )
        for index, output in enumerate((0, 1, 3, 5))
    ]
    if include_failed:
        rows.append(dict(status="error", output_tokens=3))
    (run.out / "result/requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    def calibrate():
        log_summary.write_calibration(
            run,
            replay_validator=accepted_replay,
            result_dir=run.out / "result",
            replay_rc=0,
            wall_seconds=1,
            stalled=False,
        )

    if include_failed:
        with pytest.raises(SystemExit, match="1"):
            calibrate()
    else:
        calibrate()

    stats = json.loads((run.out / "calibration.json").read_text(encoding="utf-8"))
    assert stats["success"] == 4
    assert stats["ok"] is (not include_failed)
    assert stats["latency_coverage"] == {
        "ttft_s": {"expected": 4, "actual": 4},
        "tpot_ms": {"expected": 2, "actual": 2},
    }
    assert "incomplete_latency_metrics" not in stats
    assert stats["ttft_s"]["n"] == 4
    assert stats["tpot_ms"]["n"] == 2
    published = list((run.out / "published").rglob("*.json"))
    assert len(published) == 1
    if published:
        assert published[0].read_bytes() == (run.out / "calibration.json").read_bytes()


@pytest.mark.parametrize("topology", ["pd_merged", "pd_disaggregated"])
@pytest.mark.parametrize(
    "scenario_metadata",
    [{}, {"scenario": None}, {"scenario": ""}, {"scenario": " \t"}, {"scenario": 1}],
    ids=["missing", "null", "empty", "whitespace", "non_string"],
)
def test_publication_requires_scenario(calibration_run, topology, scenario_metadata):
    run = calibration_run
    stats = dict(
        ok=True,
        router_policy="cache_aware",
        topology=topology,
        concurrency=16,
        task_num=8,
        **scenario_metadata,
    )
    (run.out / "calibration.json").write_text(json.dumps(stats), encoding="utf-8")

    log_summary.emit_run_summary(run, stats, replay_rc=0, stalled=False)
    assert not list((run.out / "published").rglob("*.json"))
    assert (
        json.loads((run.out / "calibration.json").read_text(encoding="utf-8")) == stats
    )


def test_same_policy_topologies_publish_separate_results(calibration_run):
    run = calibration_run
    published = []
    for prefix, topology in [
        ("pd_merge", "pd_merged"),
        ("pd_disagg", "pd_disaggregated"),
    ]:
        stats = dict(
            ok=True,
            scenario=f"{prefix}_cache_aware",
            router_policy="cache_aware",
            topology=topology,
            concurrency=16,
            task_num=8,
        )
        (run.out / "calibration.json").write_text(json.dumps(stats), encoding="utf-8")
        log_summary.emit_run_summary(run, stats, replay_rc=0, stalled=False)
        expected = case_loader.router_policy_result_path(
            stats["scenario"], 16, 8, "unit_test"
        )
        assert expected.is_file()
        published.append((expected, stats))

    assert published[0][0] != published[1][0]
    for path, stats in published:
        assert json.loads(path.read_text(encoding="utf-8")) == stats


@pytest.mark.parametrize("prefill_count", [0, 2])
@pytest.mark.parametrize("jct_count", [None, 0, 8])
def test_publication_schema_and_precomputed_jct(
    calibration_run, prefill_count, jct_count
):
    run = calibration_run
    run.case.prefill_count = prefill_count
    prefix = "pd_disagg" if prefill_count else "pd_merge"
    run.case.scenario = f"{prefix}_kv_aware"
    result = run.out / "result"
    row = dict(
        request_id="request-0-0",
        session_id="session-0",
        status="success",
        ttft_seconds=0.1,
        latency_seconds=0.5,
        input_tokens=12,
        output_tokens=3,
    )
    (result / "requests.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    duration = dict(mean=1.5, p50=1.4, p95=2.0, p99=2.1)
    if jct_count is not None:
        duration["n"] = jct_count
    (result / "summary.json").write_text(
        json.dumps(
            {"tasks": {"duration_seconds": duration}}
            if prefill_count
            else {"duration_seconds": duration}
        ),
        encoding="utf-8",
    )

    if jct_count == 0:
        with pytest.raises(SystemExit, match="1"):
            log_summary.write_calibration(
                run,
                replay_validator=accepted_replay,
                result_dir=result,
                replay_rc=0,
                wall_seconds=1,
                stalled=False,
            )
        _assert_failed_result(run)
        return

    log_summary.write_calibration(
        run,
        replay_validator=accepted_replay,
        result_dir=result,
        replay_rc=0,
        wall_seconds=1,
        stalled=False,
    )
    published = case_loader.router_policy_result_path(
        run.case.scenario, 16, run.case.task_num, "unit_test"
    )
    stats = json.loads(published.read_text(encoding="utf-8"))
    assert stats["ok"] is True
    assert stats["scenario"] == run.case.scenario
    assert stats["router_policy"] == stats["arm"] == "kv_aware"
    assert stats["topology"] == ("pd_disaggregated" if prefill_count else "pd_merged")
    assert stats["jct_s"]["n"] == jct_count


@pytest.mark.parametrize("prefill_count", [0, 2], ids=["pd_merge", "pd_disagg"])
def test_session_jct_precedes_request_and_setup_durations(
    calibration_run, prefill_count
):
    run = calibration_run
    run.case.prefill_count = prefill_count
    run.case.task_num = run.case.concurrency = 6
    run.case.policy = "cache_aware"
    prefix = "pd_disagg" if prefill_count else "pd_merge"
    run.case.scenario = f"{prefix}_cache_aware"
    rows = [
        dict(
            request_id=f"request-{index}",
            session_id=f"session-{index // 6}",
            status="success",
            ttft_seconds=0.1,
            latency_seconds=1.0,
            input_tokens=12,
            output_tokens=10,
            duration_seconds=1.0,
        )
        for index in range(36)
    ]
    (run.out / "result/requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    duration = dict(n=6, mean=120.0, p50=120.0, p95=120.0, p99=120.0)
    (run.out / "result/summary.json").write_text(
        json.dumps(
            {
                "setup": {"duration_seconds": 0.01},
                "requests": {"duration_seconds": {"mean": 1.0}},
                "tasks": {"duration_seconds": duration},
            }
        ),
        encoding="utf-8",
    )

    stats = _calibrate_prefill(run)

    assert stats["ok"] is True
    assert stats["jct_s"] == duration
    assert stats["latency_s"]["mean"] == 1.0
    published = case_loader.router_policy_result_path(
        run.case.scenario, 6, 6, "unit_test"
    )
    assert published.read_bytes() == (run.out / "calibration.json").read_bytes()


@pytest.mark.parametrize(
    "summary",
    [
        None,
        "{}",
        '{"duration_seconds":{"mean":1,"p50":1,"p95":1,"p99":1}}',
        '{"tasks":{"duration_seconds":{"mean":null,"p50":120,"p95":120,"p99":120}}}',
        "not json",
    ],
    ids=["missing", "empty", "wrong_scope", "invalid", "malformed"],
)
def test_pd_rejects_request_duration_without_session_jct(prefill_run, summary, capsys):
    run = prefill_run
    path = run.out / "result/summary.json"
    if summary is None:
        path.unlink()
    else:
        path.write_text(summary, encoding="utf-8")

    with pytest.raises(SystemExit, match="1"):
        _calibrate_prefill(run)

    stats = json.loads((run.out / "calibration.json").read_text(encoding="utf-8"))
    assert stats["requests"] == stats["success"] == 1
    assert stats["ok"] is False
    assert stats["missing_latency_metrics"] == ["jct_s"]
    assert "missing latency measurements: jct_s" in capsys.readouterr().out
    _assert_failed_result(run)


@pytest.mark.parametrize("scenario", ["pd-disagg-cache-aware", "pd_merge_cache_aware"])
def test_loaded_scenario_keeps_its_name_across_concurrency(
    tmp_path, monkeypatch, scenario
):
    path = tmp_path / "case.json"
    path.write_text(
        json.dumps(
            {
                "id": scenario,
                "runtime": {"model": "test-model", "trace_path": "trace.jsonl"},
                "router_params": {"policy": "cache_aware"},
                "benchmark_params": {"max-concurrency": [8, 16]},
            }
        ),
        encoding="utf-8",
    )
    package = tmp_path / "vllm"
    package.mkdir()
    (package / "vllm-rs").touch()
    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(__file__=str(package / "__init__.py"))
    )
    monkeypatch.setattr(
        case_loader,
        "packaged_replay_agentx_yaml",
        lambda trace_type: tmp_path / "replay.yaml",
    )
    cases = [case_loader.load_router_policy_case(path, concurrency=c) for c in (8, 16)]
    assert [case.scenario for case in cases] == [scenario, scenario]
    assert [case.policy for case in cases] == ["cache_aware", "cache_aware"]
    assert cases[0].id != cases[1].id


def _write_prefill_snapshot(run, phase, worker, *, hits, queries, computed, extra=""):
    destination = run.out / phase / f"engine{worker}.prom"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(
        'vllm:request_success_total{engine="0"} 1\n'
        f'vllm:prefix_cache_hits_total{{engine="0"}} {hits}\n'
        f'vllm:prefix_cache_queries_total{{engine="0"}} {queries}\n'
        'vllm:prompt_tokens_by_source_total{engine="0",source="local_compute"} '
        f"{computed}\n" + extra,
        encoding="utf-8",
    )


@pytest.fixture
def prefill_run(calibration_run):
    run = calibration_run
    run.case.worker_count = 4
    row = dict(
        request_id="request-0-0",
        session_id="session-0",
        status="success",
        ttft_seconds=0.1,
        latency_seconds=0.5,
        input_tokens=12,
        output_tokens=3,
        duration_seconds=1.0,
    )
    (run.out / "result/requests.jsonl").write_text(json.dumps(row), encoding="utf-8")
    for worker in range(4):
        _write_prefill_snapshot(
            run, "before", worker, hits=20, queries=100, computed=80
        )
        _write_prefill_snapshot(
            run, "after", worker, hits=40, queries=200, computed=160
        )
    return run


def _calibrate_prefill(run):
    log_summary.write_calibration(
        run,
        replay_validator=accepted_replay,
        result_dir=run.out / "result",
        replay_rc=0,
        wall_seconds=1,
        stalled=False,
    )
    return json.loads((run.out / "calibration.json").read_text(encoding="utf-8"))


def test_supplied_replay_validator_can_prevent_publication(prefill_run):
    run = prefill_run
    calls = []

    def reject_replay(result_dir, rows, *, task_num):
        calls.append((result_dir, rows, task_num))
        return {"errors": ["injected replay validation failure"]}

    with pytest.raises(SystemExit, match="1"):
        log_summary.write_calibration(
            run,
            replay_validator=reject_replay,
            result_dir=run.out / "result",
            replay_rc=0,
            wall_seconds=1,
            stalled=False,
        )
    assert len(calls) == 1
    result_dir, rows, task_num = calls[0]
    assert result_dir == run.out / "result"
    assert len(rows) == 1
    assert task_num == run.case.task_num
    stats = json.loads((run.out / "calibration.json").read_text(encoding="utf-8"))
    assert stats["ok"] is False
    assert stats["replay_validation"]["errors"] == [
        "injected replay validation failure"
    ]
    _assert_failed_result(run)


@pytest.mark.parametrize(
    "prefill_count,policy",
    [(0, "kv_aware"), (0, "kv_aware_aff"), (2, "kv_aware")],
    ids=["merged_kv", "merged_affinity", "pd_kv"],
)
def test_unavailable_kv_index_fails_before_publication(
    prefill_run, prefill_count, policy, capsys
):
    run = prefill_run
    run.case.prefill_count = prefill_count
    run.case.policy = policy
    prefix = "pd_disagg" if prefill_count else "pd_merge"
    suffix = "kv_aware_affinity" if policy == "kv_aware_aff" else policy
    run.case.scenario = f"{prefix}_{suffix}"
    snapshot = run.out / "after/router.prom"
    snapshot.write_text(
        'vllm_router_kv_placement_lookups_total{result="index_unavailable"} 100\n'
        'vllm_router_kv_routing_inputs_total{transport="grpc",result="prepared"} 64\n',
        encoding="utf-8",
    )

    with pytest.raises(SystemExit, match="1"):
        _calibrate_prefill(run)

    stats = json.loads((run.out / "calibration.json").read_text(encoding="utf-8"))
    assert stats["requests"] == stats["success"] == 1
    assert stats["ok"] is False
    assert "zero KV placement lookups" in capsys.readouterr().out
    _assert_failed_result(run)


@pytest.mark.parametrize(
    "prefill_count,policy",
    [(0, "kv_aware"), (0, "kv_aware_aff"), (2, "kv_aware")],
    ids=["merged_kv", "merged_affinity", "pd_kv"],
)
@pytest.mark.parametrize("result", ["hit", "miss"])
def test_verified_kv_lookup_allows_publication(
    prefill_run, prefill_count, policy, result
):
    run = prefill_run
    run.case.prefill_count = prefill_count
    run.case.policy = policy
    prefix = "pd_disagg" if prefill_count else "pd_merge"
    suffix = "kv_aware_affinity" if policy == "kv_aware_aff" else policy
    run.case.scenario = f"{prefix}_{suffix}"
    snapshot = run.out / "after/router.prom"
    # Labels can be reordered and additional labels must not hide valid activity.
    with snapshot.open("a", encoding="utf-8") as stream:
        stream.write(
            f'vllm_router_kv_placement_lookups_total{{worker="0",result="{result}"}} 2\n'
            f'vllm_router_kv_placement_lookups_total{{result="{result}",worker="1"}} 3\n'
        )
    stats = _calibrate_prefill(run)

    assert stats["ok"] is True
    checks = stats["router_policy_checks"]
    assert checks["errors"] == []
    assert checks["placement_lookups"][result] == (6 if result == "miss" else 5)
    if policy == "kv_aware":
        assert "affinity" not in checks
    else:
        assert checks["affinity"]["stage"] == "regular"
    published = case_loader.router_policy_result_path(
        run.case.scenario, 16, run.case.task_num, "unit_test"
    )
    assert published.read_bytes() == (run.out / "calibration.json").read_bytes()


@pytest.mark.parametrize("prefill_count", [0, 2], ids=["pd_merge", "pd_disagg"])
@pytest.mark.parametrize("sample", [None, "", "0", "NaN", "+Inf", "-1", "invalid"])
def test_missing_or_invalid_lookup_counters_fail(prefill_run, prefill_count, sample):
    run = prefill_run
    run.case.prefill_count = prefill_count
    run.case.policy = "kv_aware"
    snapshot = run.out / "after/router.prom"
    if sample is None:
        snapshot.unlink()
    elif sample == "":
        snapshot.write_text("# no lookup samples\n", encoding="utf-8")
    else:
        snapshot.write_text(
            f'vllm_router_kv_placement_lookups_total{{result="hit"}} {sample}\n',
            encoding="utf-8",
        )
    with pytest.raises(SystemExit, match="1"):
        _calibrate_prefill(run)
    stats = json.loads((run.out / "calibration.json").read_text(encoding="utf-8"))
    assert len(stats["router_policy_checks"]["errors"]) == 1
    assert "sha256_cbor" in stats["router_policy_checks"]["errors"][0]
    _assert_failed_result(run)


@pytest.mark.parametrize(
    "metric,labels,passes",
    [
        (
            "prefix_routing",
            'policy="kv_aware",stage="regular",outcome="sticky_hit"',
            True,
        ),
        (
            "prefix_routing",
            'policy="cache_aware",stage="regular",outcome="sticky_hit"',
            False,
        ),
        (
            "prefix_routing",
            'policy="kv_aware",stage="prefill",outcome="sticky_hit"',
            False,
        ),
        (
            "prefix_routing",
            'policy="kv_aware",stage="regular",outcome="prefix_cost"',
            False,
        ),
        ("pd_affinity", 'stage="decode",outcome="bind"', False),
    ],
)
def test_affinity_requires_the_matching_stage_and_outcome(
    prefill_run, metric, labels, passes, capsys
):
    run = prefill_run
    run.case.prefill_count = 0
    run.case.policy = "kv_aware_aff"
    run.case.scenario = "pd_merge_kv_aware_affinity"
    (run.out / "after/router.prom").write_text(
        'vllm_router_kv_placement_lookups_total{result="miss"} 1\n'
        f"vllm_router_{metric}_decisions_total{{{labels}}} 1\n",
        encoding="utf-8",
    )
    if passes:
        assert _calibrate_prefill(run)["ok"] is True
    else:
        with pytest.raises(SystemExit, match="1"):
            _calibrate_prefill(run)
        stats = json.loads((run.out / "calibration.json").read_text(encoding="utf-8"))
        assert len(stats["router_policy_checks"]["errors"]) == 1
        assert "affinity decisions" in capsys.readouterr().out
        _assert_failed_result(run)


@pytest.mark.parametrize("prefill_count", [0, 2], ids=["pd_merge", "pd_disagg"])
def test_cache_aware_skips_index_and_affinity_checks(prefill_run, prefill_count):
    run = prefill_run
    run.case.policy = "cache_aware"
    run.case.prefill_count = prefill_count
    (run.out / "after/router.prom").unlink()
    stats = _calibrate_prefill(run)
    assert stats["ok"] is True
    assert stats["router_policy_checks"] == {"errors": []}


def test_prefill_deltas_exclude_decode_and_copy_to_results(prefill_run):
    run = prefill_run
    ignored = (
        'vllm:prompt_tokens_by_source_total{source="local_cache_hit"} 900000\n'
        'vllm:prompt_tokens_by_source_total{source="external_kv_transfer"} 900000\n'
        'vllm:prompt_tokens_by_source_total{source="local_compute_extra"} 900000\n'
        r'vllm:prompt_tokens_by_source_total{model_name="source=\"local_compute\"",source="local_cache_hit"} 900000'
        "\n"
    )
    _write_prefill_snapshot(
        run,
        "before",
        0,
        hits=20,
        queries=100,
        computed=20,
        extra='vllm:prompt_tokens_by_source_total{source="local_compute",engine="1"} 60\n'
        + ignored,
    )
    _write_prefill_snapshot(
        run,
        "after",
        0,
        hits=60,
        queries=200,
        computed=50,
        extra='vllm:prompt_tokens_by_source_total{engine="1",source="local_compute"} 90\n'
        + ignored,
    )
    _write_prefill_snapshot(run, "before", 1, hits=10, queries=50, computed=40)
    _write_prefill_snapshot(run, "after", 1, hits=70, queries=350, computed=280)
    for worker in (2, 3):
        _write_prefill_snapshot(run, "before", worker, hits=0, queries=0, computed=0)
        _write_prefill_snapshot(
            run, "after", worker, hits=9999, queries=10000, computed=500000
        )

    stats = _calibrate_prefill(run)
    assert stats["prefill"] == {
        "prefix_cache_hit_rate": 0.25,
        "new_prompt_tokens": 300,
        "new_prompt_tokens_max_mean": 1.6,
        "workers": [
            dict(
                worker_index=0,
                prefix_cache_hits=40,
                prefix_cache_queries=100,
                new_prompt_tokens=60,
            ),
            dict(
                worker_index=1,
                prefix_cache_hits=60,
                prefix_cache_queries=300,
                new_prompt_tokens=240,
            ),
        ],
        "unavailable_metrics": [],
    }
    published = case_loader.router_policy_result_path(
        run.case.scenario, 16, run.case.task_num, "unit_test"
    )
    assert published.read_bytes() == (run.out / "calibration.json").read_bytes()


@pytest.mark.parametrize(
    "worker_count,prefill_count,indices,tokens,skew",
    [
        (4, 0, [0, 1, 2, 3], 2160, 1000 / 540),
        (2, 1, [0], 80, 1),
        (4, 2, [0, 1], 160, 1),
    ],
    ids=["pd_merge", "1p1d", "2p2d"],
)
def test_prefill_workers_follow_topology(
    prefill_run, worker_count, prefill_count, indices, tokens, skew
):
    run = prefill_run
    run.case.worker_count = worker_count
    run.case.prefill_count = prefill_count
    if not prefill_count:
        run.case.scenario = "pd_merge_kv_aware"
    for worker in (2, 3):
        _write_prefill_snapshot(
            run, "after", worker, hits=40, queries=200, computed=1080
        )
    prefill = _calibrate_prefill(run)["prefill"]
    assert [worker["worker_index"] for worker in prefill["workers"]] == indices
    assert prefill["new_prompt_tokens"] == tokens
    assert prefill["new_prompt_tokens_max_mean"] == pytest.approx(skew)


@pytest.mark.parametrize("phase", ["before", "after"])
@pytest.mark.parametrize(
    "field,counter",
    [
        ("prefix_cache_hits", "vllm:prefix_cache_hits_total"),
        ("prefix_cache_queries", "vllm:prefix_cache_queries_total"),
        ("new_prompt_tokens", "vllm:prompt_tokens_by_source_total"),
    ],
)
def test_missing_prefill_counters_are_unknown(prefill_run, phase, field, counter):
    run = prefill_run
    path = run.out / phase / "engine0.prom"
    path.write_text(
        "\n".join(
            line
            for line in path.read_text().splitlines()
            if not line.startswith(counter)
        )
        + "\n",
        encoding="utf-8",
    )
    stats = _calibrate_prefill(run)
    assert stats["ok"] is True
    prefill = stats["prefill"]
    assert prefill["workers"][0][field] is None
    assert f"engine0.{field}" in prefill["unavailable_metrics"]
    if field == "new_prompt_tokens":
        assert prefill["new_prompt_tokens"] is None
        assert prefill["new_prompt_tokens_max_mean"] is None
        assert prefill["workers"][1][field] == 80
    else:
        assert prefill["prefix_cache_hit_rate"] is None


@pytest.mark.parametrize("value", ["NaN", "+Inf", "-1", "1e400", "invalid"])
def test_invalid_prefill_compute_counter_is_unknown(prefill_run, value):
    _write_prefill_snapshot(
        prefill_run,
        "after",
        0,
        hits=40,
        queries=200,
        computed=value,
        extra='vllm:prompt_tokens_by_source_total{engine="1",source="local_compute"} 10\n',
    )
    stats = _calibrate_prefill(prefill_run)
    assert stats["ok"] is True
    assert stats["prefill"]["new_prompt_tokens"] is None
    assert stats["prefill"]["workers"][0]["new_prompt_tokens"] is None
    assert "engine0.new_prompt_tokens" in stats["prefill"]["unavailable_metrics"]


def test_prefill_counter_reset_is_unknown(prefill_run):
    _write_prefill_snapshot(prefill_run, "after", 0, hits=40, queries=200, computed=40)
    stats = _calibrate_prefill(prefill_run)
    assert stats["ok"] is True
    assert stats["prefill"]["new_prompt_tokens"] is None
    assert "engine0.new_prompt_tokens" in stats["prefill"]["unavailable_metrics"]


def test_zero_prefill_counters_are_preserved(prefill_run):
    for phase in ("before", "after"):
        for worker in range(4):
            _write_prefill_snapshot(
                prefill_run, phase, worker, hits=0, queries=0, computed=0
            )
    prefill = _calibrate_prefill(prefill_run)["prefill"]
    assert prefill["new_prompt_tokens"] == 0
    assert prefill["new_prompt_tokens_max_mean"] is None
    assert prefill["prefix_cache_hit_rate"] is None
    assert prefill["unavailable_metrics"] == []


@pytest.mark.parametrize(
    "bad_row,replay_rc,valid_tail",
    [
        (b'{"request_id":', 42, False),
        (b'{"request_id":"\xe4\xb8', 0, False),
        (b"not json", 0, True),
        (b"null", 0, True),
    ],
    ids=["truncated", "split-utf8", "middle", "non-object"],
)
def test_bad_request_row_retains_complete_measurements(
    prefill_run, bad_row, replay_rc, valid_tail, capsys
):
    run = prefill_run
    requests = run.out / "result/requests.jsonl"
    valid = requests.read_bytes()
    tail = b"\n" + valid.replace(b"request-0-0", b"request-0-1") if valid_tail else b""
    requests.write_bytes(valid + b"\n\n" + bad_row + tail)
    observed = []

    def validate(result_dir, rows, *, task_num):
        observed.extend(r["request_id"] for r in rows)
        return {"errors": ["incomplete replay"] if replay_rc else []}

    with pytest.raises(SystemExit) as failure:
        log_summary.write_calibration(
            run,
            replay_validator=validate,
            result_dir=requests.parent,
            replay_rc=replay_rc,
            wall_seconds=1,
            stalled=False,
        )
    assert failure.value.code == 1
    assert observed == (
        ["request-0-0", "request-0-1"] if valid_tail else ["request-0-0"]
    )
    _assert_failed_result(run)
    output = capsys.readouterr().out
    stats = _summary_stats(output)
    assert stats["ok"] is False
    assert (
        stats["requests"] == stats["success"] == stats["ttft_s"]["n"] == len(observed)
    )
    errors = stats["replay_validation"]["errors"]
    assert any("requests.jsonl line 3" in error for error in errors)
    assert "DIAGNOSTIC replay completeness: requests.jsonl line 3" in output
    if replay_rc:
        assert "incomplete replay" in errors
        assert "DIAGNOSTIC replay failed (exit 42)" in output


@pytest.mark.parametrize(
    "field,value",
    [
        ("input_tokens", "12"),
        ("output_tokens", "3"),
        ("input_tokens", -1),
        ("output_tokens", -1),
        ("input_tokens", True),
        ("output_tokens", 1.5),
        pytest.param("input_tokens", 10**400, id="huge-input"),
        pytest.param("output_tokens", 10**400, id="huge-output"),
        ("output_tokens", float("inf")),
        ("input_tokens", None),
        ("output_tokens", None),
        pytest.param("ttft_seconds", 10**400, id="huge-ttft"),
        ("latency_seconds", float("inf")),
        ("latency_seconds", 1e308),
        ("duration_seconds", float("nan")),
        ("finished_at", "invalid"),
    ],
)
def test_invalid_success_fields_keep_other_measurements(
    prefill_run, field, value, capsys
):
    run = prefill_run
    result = run.out / "result"
    requests = result / "requests.jsonl"
    valid = json.loads(requests.read_bytes())
    valid.update(started_at="2026-01-01T00:00:00Z", finished_at="2026-01-01T00:00:01Z")
    ids = _write_replay_artifacts(result, {"session": ["a", "b", "c"]}, ["session"])
    rows = [{**valid, **identity} for identity in ids]
    rows[1].update(ttft_seconds=0.4, finished_at="2026-01-01T00:01:00Z")
    if value is None:
        del rows[1][field]
    else:
        rows[1][field] = value
    lines = [json.dumps(row).replace("Infinity", "1e400") for row in rows]
    requests.write_text("\n" + "\n".join(lines), encoding="utf-8")

    with pytest.raises(SystemExit, match="1"):
        log_summary.write_calibration(
            run,
            replay_validator=partial(validate_replay, expected_inventory=(1, 3)),
            result_dir=result,
            replay_rc=0,
            wall_seconds=1,
            stalled=False,
        )
    _assert_failed_result(run)
    output = capsys.readouterr().out
    stats = _summary_stats(output)
    assert stats["success"] == stats["requests"] == 3
    assert stats["replay_validation"]["observed_requests"] == 3
    (error,) = stats["replay_validation"]["errors"]
    assert "requests.jsonl line 3" in error and field in error
    assert f"DIAGNOSTIC replay completeness: {error}" in output
    assert stats["input_tokens"] == 24 and stats["output_tokens"] == 6
    assert stats["throughput_tok_s"] == 6
    assert stats["ttft_s"]["n"] == stats["tpot_ms"]["n"] == 2
    assert stats["ttft_s"]["mean"] == pytest.approx(0.1)
    assert stats["tpot_ms"]["mean"] == pytest.approx(200)


@pytest.mark.parametrize("blocked", [False, True])
def test_nonfinite_wall_time_fails_calibration(prefill_run, blocked, capsys):
    if blocked:
        (prefill_run.out / "calibration.json").mkdir()
    with pytest.raises(SystemExit, match="1"):
        log_summary.write_calibration(
            prefill_run,
            replay_validator=accepted_replay,
            result_dir=prefill_run.out / "result",
            replay_rc=0,
            wall_seconds=float("inf"),
            stalled=False,
        )
    captured = capsys.readouterr()
    (report,) = (prefill_run.out / "published").rglob("*.json")
    stats = _summary_stats(captured.out)
    assert json.loads(report.read_bytes()) == stats
    assert stats["ok"] is False and stats["wall_seconds"] is None
    assert "DIAGNOSTIC non-finite measurements: wall_seconds" in captured.out
    assert ("Could not save performance result" in captured.err) is blocked


@pytest.mark.parametrize("blocked", ["results", "calibration", "both"])
@pytest.mark.parametrize(
    "replay_rc,snapshot_errors,diagnostic",
    [
        (42, [], "replay failed (exit 42)"),
        (0, ["metrics snapshot failed"], "metrics snapshot failed"),
    ],
    ids=["replay", "snapshot"],
)
def test_archive_error_preserves_failure_summary(
    prefill_run, replay_rc, snapshot_errors, diagnostic, blocked, monkeypatch, capsys
):
    run = prefill_run
    published = run.out / "published"
    calibration = run.out / "calibration.json"
    if blocked in {"results", "both"}:
        published.write_text("blocks results directory", encoding="utf-8")
    if blocked in {"calibration", "both"}:
        calibration.write_text('{"ok": true, "stale": true}', encoding="utf-8")
        replace = type(calibration).replace

        def fail_calibration(path, target):
            if target == calibration:
                raise OSError("calibration unavailable")
            return replace(path, target)

        monkeypatch.setattr(type(calibration), "replace", fail_calibration)
    with pytest.raises(SystemExit) as failure:
        log_summary.write_calibration(
            run,
            replay_validator=accepted_replay,
            result_dir=run.out / "result",
            replay_rc=replay_rc,
            wall_seconds=float("inf"),
            stalled=False,
            snapshot_errors=snapshot_errors,
        )
    assert failure.value.code == 1
    captured = capsys.readouterr()
    assert "Could not save performance result" in captured.err
    assert f"DIAGNOSTIC {diagnostic}" in captured.out
    assert f"cell_dir: {run.out.resolve()}" in captured.out
    stats = _summary_stats(captured.out)
    assert stats["ok"] is False
    assert stats["wall_seconds"] is None
    assert stats["returncode"] == replay_rc
    assert stats["snapshot_errors"] == snapshot_errors
    if blocked == "results":
        assert json.loads(calibration.read_text(encoding="utf-8")) == stats
    else:
        assert "calibration unavailable" in captured.err
        assert json.loads(calibration.read_text(encoding="utf-8"))["stale"] is True
    if blocked == "calibration":
        (report,) = published.rglob("*.json")
        assert json.loads(report.read_text(encoding="utf-8")) == stats
        assert f"results_json: {report.resolve()}" in captured.out
    else:
        assert "results_json:" not in captured.out


def test_archive_error_preserves_diagnostics_for_unserializable_stats(
    prefill_run, capsys
):
    run = prefill_run
    with pytest.raises(SystemExit) as failure:
        log_summary.write_calibration(
            run,
            replay_validator=lambda *args, **kw: {"errors": [], "detail": object()},
            result_dir=run.out / "result",
            replay_rc=42,
            wall_seconds=1,
            stalled=False,
        )
    assert failure.value.code == 1
    captured = capsys.readouterr()
    assert "Could not save performance result" in captured.err
    assert "DIAGNOSTIC replay failed (exit 42)" in captured.out
    assert _summary_stats(captured.out)["replay_validation"]["detail"] is None
    assert "results_json:" not in captured.out


@pytest.mark.parametrize("blocked", ["results", "calibration"])
@pytest.mark.parametrize("passes", [False, True])
def test_archive_error_preserves_threshold_retries(
    prefill_run, passes, blocked, capsys
):
    run = prefill_run
    root = run.out / "published"
    calibration = run.out / "calibration.json"
    if blocked == "results":
        root.write_text("blocks results directory", encoding="utf-8")
    else:
        calibration.mkdir()
    config = BaselineConfig.from_case(
        {
            "retry": 2,
            "baseline_metrics": {
                "ttft_s.mean": {
                    "baseline": 1 if passes else 0.01,
                    "direction": "lower",
                    "improvement_pct": 0,
                }
            },
        },
        where="case.json",
    )
    attempts = []

    def measure(attempt):
        attempts.append(attempt.number)
        log_summary.write_calibration(
            run,
            replay_validator=accepted_replay,
            result_dir=run.out / "result",
            replay_rc=0,
            wall_seconds=1,
            stalled=False,
            baseline=attempt,
        )

    with pytest.raises(OSError if passes else BaselineRegression):
        run_with_baseline(config, measure)
    assert attempts == ([1] if passes else [1, 2, 3])
    if blocked == "results":
        assert json.loads(calibration.read_text(encoding="utf-8"))["ok"] is passes
    else:
        reports = [
            json.loads(p.read_text(encoding="utf-8")) for p in root.rglob("*.json")
        ]
        assert sorted(r["attempt"] for r in reports) == ([] if passes else attempts)
        assert all(r["ok"] is False for r in reports)
    if not passes:
        captured = capsys.readouterr()
        assert "Could not save performance result" in captured.err
        assert captured.out.count("results_json:") == (
            len(attempts) if blocked == "calibration" else 0
        )
        assert captured.out.count("STATS ") == len(attempts)


@pytest.mark.parametrize("metric", ["mean", "p50"])
def test_nonfinite_calibration_is_strict_json(prefill_run, metric):
    run = prefill_run
    summary = run.out / "result/summary.json"
    duration = dict(n=1, mean=1, p50=1, median=1, p95=1, p99=1)
    duration[metric] = float("inf")
    summary.write_text(
        json.dumps({"tasks": {"duration_seconds": duration}}).replace(
            "Infinity", "1e400"
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="1"):
        _calibrate_prefill(run)

    def reject_constant(value):
        raise ValueError(f"invalid JSON constant: {value}")

    published = list((run.out / "published").rglob("*.json"))
    assert len(published) == 1
    for path in [run.out / "calibration.json", *published]:
        stats = json.loads(
            path.read_text(encoding="utf-8"), parse_constant=reject_constant
        )
        assert stats["ok"] is False
        assert stats["jct_s"][metric] is None
        assert stats["nonfinite_metrics"] == [f"jct_s.{metric}"]
        assert stats["missing_latency_metrics"] == ["jct_s"]


@pytest.mark.parametrize("baseline_enabled", [False, True])
def test_timestamp_reaches_published_calibration(prefill_run, baseline_enabled):
    run = prefill_run
    run.case.result_timestamp = "20260101_000000_123456"
    attempt = None
    if baseline_enabled:
        config = BaselineConfig.from_case(
            {
                "baseline_metrics": {
                    "ttft_s.mean": {
                        "baseline": 1,
                        "direction": "lower",
                        "improvement_pct": 0,
                    }
                }
            },
            where="case.json",
        )
        attempt = BaselineAttempt(1, 1, config.metrics)
    log_summary.write_calibration(
        run,
        replay_validator=accepted_replay,
        result_dir=run.out / "result",
        replay_rc=0,
        wall_seconds=1,
        stalled=False,
        baseline=attempt,
    )
    published = list((run.out / "published").rglob("*.json"))
    assert len(published) == 1
    assert published[0].parent == (
        run.out / "published" / f"{run.case.scenario}_{run.case.result_timestamp}"
    )
    stats = json.loads(published[0].read_text(encoding="utf-8"))
    assert stats["timestamp"] == run.case.result_timestamp
    assert "execution_id" not in stats
    assert "execution_started_at" not in stats
    assert stats["ok"] is True
    assert published[0].read_bytes() == (run.out / "calibration.json").read_bytes()
