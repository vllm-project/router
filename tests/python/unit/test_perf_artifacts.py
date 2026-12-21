"""CI retains performance JSON attempts without moving diagnostic run files."""

import copy
import json
import re
from pathlib import Path

import pytest
import yaml

from tests.python.e2e.perf import path
from tests.python.e2e.perf.baseline import BaselineAttempt

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


@pytest.mark.parametrize("suite", ["grpc", "l1_encode", "router_policy"])
def test_diagnostics_keep_the_run_root(tmp_path, monkeypatch, suite):
    monkeypatch.setattr(path, "_E2E_DIR", tmp_path)
    assert path.get_perf_results_dir(suite) == tmp_path / "results/perf" / suite
    assert path.get_perf_run_dir(suite) == tmp_path / "run/perf" / suite


def test_ungated_measurement_is_saved_once_in_results(tmp_path, monkeypatch):
    monkeypatch.setattr(path, "_E2E_DIR", tmp_path)
    output = path.get_perf_results_dir("grpc") / "case"
    attempt = BaselineAttempt(1, 1, ())
    with attempt.archive_wave(
        {"wave": {"summary": {"count": 8}}},
        suite="grpc",
        results_dir=output,
        wave_id="hit099_c4_r8",
    ) as result:
        assert result == output / "hit099_c4_r8.json"
    assert len(list(output.rglob("*.json"))) == 1
    assert json.loads(result.read_text(encoding="utf-8"))["ok"] is True
    assert not path.get_perf_run_dir("grpc").exists()


@pytest.mark.parametrize("without_grpc_job", [False, True])
def test_nightly_uploads_json_and_keeps_component_logs_under_run(
    tmp_path, without_grpc_job
):
    root = Path(__file__).resolve().parents[3]
    pipeline = yaml.safe_load(
        (root / ".buildkite/test-nightly.yml").read_text(encoding="utf-8")
    )
    steps = [
        step
        for group in pipeline["steps"]
        for step in group.get("steps", [])
        if not without_grpc_job or step.get("key") != "grpc-perf-e2e"
    ]
    _assert_perf_artifacts(steps, tmp_path)


def _assert_perf_artifacts(steps, tmp_path):
    suites = set()
    for step in steps:
        command = step.get("command", "")
        if isinstance(command, list):
            command = "\n".join(command)
        match = re.search(r"\btests/python/e2e/perf/([^/\s]+)(?:/|\s|$)", command)
        if match is None:
            continue
        suite = match[1]
        patterns = step.get("artifact_paths", [])
        suites.add(suite)
        summaries = [
            tmp_path / f"tests/python/e2e/results/perf/{suite}/case" / name
            for name in ("wave.json", "wave-retry-1.json")
        ]
        for summary in summaries:
            summary.parent.mkdir(parents=True, exist_ok=True)
            summary.write_text('{"ok": false}', encoding="utf-8")
        matched = {
            p for pattern in patterns for p in tmp_path.glob(pattern) if p.is_file()
        }
        assert set(summaries) <= matched
        assert all(
            pattern.endswith(".json") for pattern in patterns if "/results/" in pattern
        )
        if suite == "router_policy":
            log = (
                tmp_path
                / "tests/python/e2e/run/perf/router_policy/c8-case-stamp/engine0.log"
            )
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("worker diagnostics", encoding="utf-8")
            assert any(log in tmp_path.glob(pattern) for pattern in patterns)
    assert {"l1_encode", "router_policy"} <= suites


@pytest.mark.parametrize("without_grpc_job", [False, True])
@pytest.mark.parametrize("problem", ["missing", "retry-only"])
def test_incomplete_artifact_rules_are_rejected(tmp_path, without_grpc_job, problem):
    root = Path(__file__).resolve().parents[3]
    pipeline = yaml.safe_load(
        (root / ".buildkite/test-nightly.yml").read_text(encoding="utf-8")
    )
    steps = [
        step
        for group in pipeline["steps"]
        for step in group.get("steps", [])
        if not without_grpc_job or step.get("key") != "grpc-perf-e2e"
    ]
    jobs = [
        step
        for step in steps
        if "tests/python/e2e/perf/" in str(step.get("command", ""))
    ]
    assert jobs
    for job in jobs:
        broken = copy.deepcopy(steps)
        step = next(s for s in broken if s.get("key") == job["key"])
        if problem == "missing":
            step.pop("artifact_paths")
        else:
            step["artifact_paths"] = [
                pattern.replace("**/*.json", "**/*-retry-*.json")
                if "/results/" in pattern
                else pattern
                for pattern in step["artifact_paths"]
            ]
        with pytest.raises(AssertionError):
            _assert_perf_artifacts(broken, tmp_path / job["key"])
