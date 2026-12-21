"""Exercise performance retries across isolated pytest/job workspaces."""

import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
pytestmark = [pytest.mark.ready, pytest.mark.cpu]


@pytest.fixture
def jobs(tmp_path):
    store = tmp_path / "artifacts"
    log = tmp_path / "executed.txt"

    def run(
        attempt,
        mode="pass",
        *,
        source_change=False,
        collection_change=False,
        ready_probe=False,
        timestamped_results=False,
        promotion_failure=False,
        suite="grpc-python-http",
        reuse_workspace=False,
        backend_results=False,
        write_candidate=False,
        write_last=False,
        native_grpc=False,
        warmup=True,
        native_ttft=3000,
        scan_error="",
        result_fault="",
        fault_phase="snapshot",
        history_fault="",
        history_failures=99,
        xfail="",
    ):
        work = tmp_path / f"job-{attempt}"
        work.mkdir(exist_ok=reuse_workspace)
        if promotion_failure:
            existing = work / "tests/python/e2e/results/perf/grpc/run-0/first.json"
            existing.parent.mkdir(parents=True)
            existing.write_text('{"current_job": true}', encoding="utf-8")
        (work / "pytest.ini").write_text(
            "[pytest]\nmarkers =\n    e2e: end-to-end test\n", encoding="utf-8"
        )
        # Only the artifact transport is replaced; pytest collects, runs fixtures,
        # classifies real exceptions, persists state and resumes in a fresh cwd.
        (work / "conftest.py").write_text(
            textwrap.dedent(
                """
                import os
                import shutil
                from pathlib import Path
                import pytest
                from tests.python.helpers import perf_job_retry

                original_copy = shutil.copyfile
                def copyfile(source, destination, *args, **kwargs):
                    blocked = Path.cwd() / "tests/python/e2e/results/perf/grpc/run-0/second.json"
                    if os.environ["PROMOTION_FAILURE"] == "1" and Path(destination) == blocked:
                        raise OSError("publishing restored result failed")
                    return original_copy(source, destination, *args, **kwargs)
                shutil.copyfile = copyfile

                original_read = Path.read_bytes
                def read_bytes(path):
                    if os.environ["MODE"] == "snapshot-error" and path.name == "last-0.json":
                        Path.read_bytes = original_read
                        raise OSError("final snapshot read failed")
                    return original_read(path)
                Path.read_bytes = read_bytes

                def lose_results(root):
                    # Keep the filesystem fault active through manifest upload.
                    if os.environ["RESULT_FAULT"] == "linux-permission":
                        root.chmod(0)
                        return
                    root.rename(Path.cwd() / "displaced-results")
                    if os.environ["RESULT_FAULT"] == "permission":
                        original_is_file = Path.is_file
                        def is_file(path):
                            if path.is_relative_to(root):
                                raise PermissionError("results remain inaccessible at session finish")
                            return original_is_file(path)
                        Path.is_file = is_file

                @pytest.hookimpl(tryfirst=True)
                def pytest_sessionfinish(session, exitstatus):
                    if os.environ["RESULT_FAULT"] and os.environ["FAULT_PHASE"] == "finish":
                        lose_results(Path.cwd() / "tests/python/e2e/results/perf/grpc")

                original_snapshot = perf_job_retry._RetrySession._result_snapshot
                def snapshot(self):
                    blocked = self.root / self.results_prefix
                    if os.environ["BACKEND_RESULTS"] == "1":
                        blocked /= os.environ["RETRY_SUITE"]
                        blocked /= "run-" + os.environ["BUILDKITE_RETRY_COUNT"]
                    failure = os.environ["SCAN_ERROR"]
                    persistent = os.environ["RESULT_FAULT"] if os.environ["FAULT_PHASE"] == "snapshot" else ""
                    if not (failure or persistent) or not (blocked / "last-0.json").exists():
                        return original_snapshot(self)
                    original_scandir = os.scandir
                    def scandir(path):
                        if Path(path) == blocked:
                            if persistent:
                                lose_results(self.root / self.results_prefix)
                                if persistent == "permission":
                                    raise PermissionError("final snapshot directory scan failed")
                                return original_scandir(path)
                            error = FileNotFoundError if failure == "missing" else PermissionError
                            raise error("final snapshot directory scan failed")
                        return original_scandir(path)
                    os.scandir = scandir
                    try:
                        return original_snapshot(self)
                    finally:
                        os.scandir = original_scandir
                perf_job_retry._RetrySession._result_snapshot = snapshot

                history_failures = 0
                original_read_text = Path.read_text
                def read_text(path, *args, **kwargs):
                    global history_failures
                    if os.environ["HISTORY_FAULT"] == "read" and path.parent.name == "1" and path.name == os.environ["RETRY_SUITE"] + ".json" and history_failures < int(os.environ["HISTORY_FAILURES"]):
                        history_failures += 1
                        raise OSError("transient history file read failure")
                    return original_read_text(path, *args, **kwargs)
                Path.read_text = read_text

                def artifact(self, operation, pattern, *args):
                    global history_failures
                    store = Path(os.environ["ARTIFACT_STORE"])
                    fault = os.environ["HISTORY_FAULT"]
                    target = "target/perf-job-retry/grpc-perf-e2e/1/" + self.filename
                    if fault in ("search", "search-output", "download", "download-missing", "json") and pattern == target and operation == ("search" if fault.startswith("search") else "download") and history_failures < int(os.environ["HISTORY_FAILURES"]):
                        history_failures += 1
                        if fault in ("search", "download"):
                            raise OSError("transient history transport failure")
                        if fault == "download-missing":
                            raise FileNotFoundError("listed manifest could not be downloaded")
                        if fault == "search-output":
                            return "unexpected-history.json|"
                        if fault == "json":
                            destination = Path(args[0]) / pattern
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            destination.write_text("{")
                            return
                    if operation == "search":
                        assert "--allow-empty-results" in args
                        if pattern == target and fault == "download-missing" and history_failures:
                            return ""
                        return pattern if (store / pattern).exists() else ""
                    if operation == "upload":
                        if os.environ["MODE"] == "upload":
                            raise OSError("upload unavailable")
                        destination = store / pattern
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(self.root / pattern, destination)
                        for path in (self.root / self.results_prefix).rglob("*.json"):
                            target = store / path.relative_to(self.root)
                            target.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(path, target)
                    else:
                        if os.environ["MODE"] == "interrupt-recovery" and pattern.endswith(self.filename):
                            raise KeyboardInterrupt("interrupted manifest download")
                        assert "--include-retried-jobs" in args
                        assert args[args.index("--build") + 1] == "build-test"
                        step = args[args.index("--step") + 1]
                        assert step == "grpc-perf-e2e" or step.startswith("job-test-")
                        destination = Path(args[0]) / pattern
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(store / pattern, destination)

                perf_job_retry._RetrySession._agent = artifact
                """
            ),
            encoding="utf-8",
        )
        (work / "test_probe.py").write_text(
            textwrap.dedent(
                """
                import os
                from pathlib import Path
                import pytest
                from tests.python.e2e.perf.baseline import BaselineConfig, BaselineRegression, run_with_baseline

                def record(name):
                    with open(os.environ["EXECUTION_LOG"], "a") as log:
                        log.write(name + "\\n")

                def result_path(name):
                    root = Path("tests/python/e2e/results/perf/grpc")
                    if os.environ["BACKEND_RESULTS"] == "1":
                        root /= os.environ["RETRY_SUITE"]
                        root /= "run-" + os.environ["BUILDKITE_RETRY_COUNT"]
                    root.mkdir(parents=True, exist_ok=True)
                    return root / name

                def test_already_passed():
                    record("passed")
                    if os.environ["TIMESTAMPED_RESULTS"] == "1":
                        directory = Path("tests/python/e2e/results/perf/grpc") / ("run-" + os.environ["BUILDKITE_RETRY_COUNT"])
                        directory.mkdir(parents=True, exist_ok=True)
                        for name in ("first", "second"):
                            (directory / (name + ".json")).write_text('{"ok": true}')
                        return
                    path = result_path("result.json")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text('{"first_attempt": true}')

                @pytest.fixture
                def scenario():
                    if os.environ["MODE"] == "setup":
                        raise AssertionError("setup failure")
                    yield
                    if os.environ["MODE"] in ("teardown", "result-teardown"):
                        raise AssertionError("teardown failure")

                @pytest.mark.xfail(condition=bool(os.environ["XFAIL"]), strict=os.environ["XFAIL"] == "strict", run=os.environ["XFAIL"] != "setup", reason="expected failure probe")
                def test_candidate(scenario):
                    record("candidate")
                    mode = os.environ["MODE"]
                    if os.environ["NATIVE_GRPC"] == "1":
                        import inspect
                        from contextlib import contextmanager
                        from benches.backend import bench_prefix_kvhit as bench
                        from tests.python.e2e.perf import path
                        from tests.python.e2e.perf.grpc import case_loader, test_prefix_kvhit_perf
                        case = case_loader.load_case_file(case_loader.CASES_DIR / "rust_grpc.json")
                        wave = next(w for w in case.waves if w.hit_rate == 0.99 and w.concurrency == 4)
                        path._E2E_DIR = Path.cwd() / "tests/python/e2e"
                        os.environ["MODEL"] = case.model
                        for key in ("MODEL_DIR", "PERF_TOKENS", "PERF_MAX_TOKENS", "PERF_EXTERNAL", "PERF_EXTERNAL_BASELINE"):
                            os.environ.pop(key, None)
                        settings = bench.read_perf_settings(bench_tokens=case.bench_tokens, bench_max_tokens=case.bench_max_tokens, router_url="")
                        settings["output_dir"] = str((result_path("native.json").parent / "native").resolve())
                        payload = {"wave": {"summary": {
                            "count": wave.requests, "ttft_ms": {"avg": float(os.environ["NATIVE_TTFT"])},
                            "e2e_ms": {"avg": 100}, "encode_ms": {"avg": 1, "p50": 1},
                            "frontend_ms": {"avg": 3.5}, "encode_reuse": {"p50": 0.99},
                        }}}
                        bench.run_prefix_kvhit_wave = lambda *args, **kwargs: payload
                        @contextmanager
                        def stack():
                            try:
                                yield "http://127.0.0.1:1"
                            finally:
                                if mode == "cleanup":
                                    raise AssertionError("in-call stack.stop failed")
                        entrypoint = test_prefix_kvhit_perf.test_prefix_kvhit_waves
                        # Support the entrypoint before and after #734 removes RUNS.
                        legacy = {"run_idx": 1} if "run_idx" in inspect.signature(entrypoint).parameters else {}
                        entrypoint(bench, stack, settings, case, wave=wave, **legacy)
                        return
                    if mode == "interrupt-call":
                        raise KeyboardInterrupt("interrupted measurement")
                    if mode == "skip":
                        pytest.skip("worker unavailable")
                    if mode == "ordinary":
                        raise AssertionError("functional failure")
                    metric = {"baseline": 200 if mode == "different-baseline" else 100,
                              "direction": "lower", "improvement_pct": 0}
                    config = BaselineConfig.from_case(
                        {"retry": 2, "baseline_metrics": {} if mode == "diagnostic" else {"latency": metric}}, where="probe"
                    )
                    def measure(attempt):
                        record("measurement")
                        if mode == "invalid":
                            attempt.check({})
                        else:
                            attempt.check({"latency": 101 if mode.startswith("swallowed-") or mode in ("threshold", "mixed", "teardown", "upload") else 90})
                    if mode.startswith("swallowed-"):
                        try:
                            run_with_baseline(config, measure)
                        except BaselineRegression:
                            if mode == "swallowed-xfail":
                                pytest.xfail("caught threshold failure")
                            if mode == "swallowed-skip":
                                pytest.skip("caught threshold failure")
                            return
                    else:
                        run_with_baseline(config, measure)
                    if os.environ["WRITE_CANDIDATE"] == "1":
                        result_path("candidate-" + os.environ["BUILDKITE_RETRY_COUNT"] + ".json").write_text('{"ok": true}')

                def test_last():
                    record("last")
                    if os.environ["MODE"] == "mixed":
                        raise AssertionError("another test failed")
                    if os.environ["WRITE_LAST"] == "1":
                        result_path("last-" + os.environ["BUILDKITE_RETRY_COUNT"] + ".json").write_text('{"ok": true}')
                """
            )
            + ("\ndef test_added(): pass\n" if collection_change else ""),
            encoding="utf-8",
        )
        if ready_probe:
            shutil.copyfile(
                ROOT / ".buildkite/probes/test_perf_job_retry.py",
                work / "test_probe.py",
            )
        env = os.environ.copy()
        env.update(
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
            PYTHONPATH=str(ROOT),
            BUILDKITE="true",
            BUILDKITE_BUILD_ID="build-test",
            BUILDKITE_STEP_KEY="grpc-perf-e2e",
            BUILDKITE_JOB_ID=f"job-test-{attempt}",
            BUILDKITE_COMMIT="different" if source_change else "commit-test",
            BUILDKITE_RETRY_COUNT=str(attempt),
            ARTIFACT_STORE=str(store),
            EXECUTION_LOG=str(log),
            MODE=mode,
            TIMESTAMPED_RESULTS=str(int(timestamped_results)),
            PROMOTION_FAILURE=str(int(promotion_failure)),
            RETRY_SUITE=suite,
            BACKEND_RESULTS=str(int(backend_results)),
            WRITE_CANDIDATE=str(int(write_candidate)),
            WRITE_LAST=str(int(write_last)),
            NATIVE_GRPC=str(int(native_grpc)),
            PERF_WARMUP=str(int(warmup)),
            NATIVE_TTFT=str(native_ttft),
            SCAN_ERROR=scan_error,
            RESULT_FAULT=result_fault,
            FAULT_PHASE=fault_phase,
            HISTORY_FAULT=history_fault,
            HISTORY_FAILURES=str(history_failures),
            XFAIL=xfail,
        )
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-c",
                "pytest.ini",
                "-p",
                "tests.python.helpers.perf_job_retry",
                f"--perf-job-retry-suite={suite}",
                "test_probe.py",
                "-q",
                "-p",
                "no:cacheprovider",
            ],
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        manifest = (
            work
            / "target/perf-job-retry/grpc-perf-e2e"
            / str(attempt)
            / f"{suite}.json"
        )
        state = (
            json.loads(manifest.read_text(encoding="utf-8"))
            if manifest.exists()
            else None
        )
        return result, state, work

    return run, store, log


def test_only_failed_scenario_runs_on_new_allocation(jobs):
    run, _, log = jobs
    first, before, _ = run(0, "threshold")
    assert first.returncode == 42, first.stdout + first.stderr
    # CI makes one measurement per job, despite retry=2 in the case config.
    assert log.read_text().splitlines() == [
        "passed",
        "candidate",
        "measurement",
        "last",
    ]
    second, after, work = run(1)
    assert second.returncode == 0, second.stdout + second.stderr
    assert log.read_text().splitlines() == [
        "passed",
        "candidate",
        "measurement",
        "last",
        "candidate",
        "measurement",
    ]
    assert after["retained"] == 2
    assert set(after["outcomes"].values()) == {"passed"}
    assert after["collected"] == before["collected"]
    assert json.loads((work / before["results"][0]).read_text(encoding="utf-8")) == {
        "first_attempt": True
    }


def test_ready_probe_remains_a_threshold_failure_after_resume(jobs):
    run, _, _ = jobs
    first, initial, _ = run(0, ready_probe=True)
    assert first.returncode == 42, first.stdout + first.stderr
    assert sorted(initial["outcomes"].values()) == ["passed", "regression"]
    assert len(initial["results"]) == 1
    second, resumed, work = run(1, ready_probe=True)
    assert second.returncode == 42, second.stdout + second.stderr
    assert resumed["retained"] == 1
    assert sorted(resumed["outcomes"].values()) == ["passed", "regression"]
    assert "Retained 1; running 1 scenarios." in second.stdout
    assert "Restored passing JSON from the original job." in second.stdout
    assert resumed["results"] == initial["results"]
    restored = json.loads((work / resumed["results"][0]).read_text(encoding="utf-8"))
    assert restored["attempt"] == 0 and restored["job_id"] == "job-test-0"


@pytest.mark.parametrize(
    "branch,expected",
    [
        ("ci/failed-scenario-retry", True),
        ("zhumingjue138:ci/failed-scenario-retry", True),
        ("another-fork:ci/failed-scenario-retry", False),
        ("main", False),
        ("ci/failed-scenario-retry-extra", False),
    ],
)
def test_ready_probe_is_branch_scoped_and_uses_real_artifacts(branch, expected):
    pipeline = yaml.safe_load(
        (ROOT / ".buildkite/test-ready.yml").read_text(encoding="utf-8")
    )
    step = next(
        step
        for step in _steps(pipeline["steps"])
        if step.get("key") == "perf-job-retry-probe"
    )
    allowed = []
    for clause in step["if"].split("||"):
        match = re.fullmatch(r'build\.branch\s*==\s*("[^"]+")', clause.strip())
        assert match is not None
        allowed.append(json.loads(match.group(1)))
    assert (branch in allowed) == expected
    assert step["retry"]["automatic"] == [{"exit_status": 42, "limit": 1}]
    assert step["agents"]["queue"] == "medium_cpu_queue_premerge"
    assert step["artifact_paths"] == [
        "tests/python/e2e/results/perf/grpc/retry-probe/passed.json"
    ]
    plugin = step["plugins"][0]["docker#v5.11.0"]
    assert plugin["mount-buildkite-agent"] is True
    assert {
        "BUILDKITE",
        "BUILDKITE_STEP_KEY",
        "BUILDKITE_COMMIT",
        "BUILDKITE_RETRY_COUNT",
    } <= set(plugin["environment"])
    assert ".buildkite/probes/test_perf_job_retry.py" in plugin["command"][-1]


def test_all_passed_session_does_not_start_fixtures_again(jobs):
    run, _, log = jobs
    first, _, _ = run(0)
    assert first.returncode == 0
    before = log.read_text()
    second, manifest, _ = run(1)
    assert second.returncode == 0, second.stdout + second.stderr
    assert manifest["retained"] == 3
    assert log.read_text() == before


@pytest.mark.parametrize(
    "fault", ["search", "search-output", "download", "download-missing", "read", "json"]
)
def test_unreadable_newer_history_cannot_adopt_an_older_green_record(jobs, fault):
    run, store, log = jobs
    first, _, _ = run(0)
    assert first.returncode == 0
    (store / "tests/python/e2e/results/perf/grpc/result.json").unlink()
    second, failed, _ = run(1, "threshold")
    assert second.returncode == 42
    before = log.read_text()
    unreadable, state, _ = run(2, "skip", history_fault=fault)
    assert unreadable.returncode == 1, unreadable.stdout + unreadable.stderr
    assert state is None
    assert log.read_text() == before
    diagnostic, resumed, _ = run(3, "diagnostic")
    assert diagnostic.returncode == 1, diagnostic.stdout + diagnostic.stderr
    assert resumed["required_baselines"] == failed["required_baselines"]
    passed, final, _ = run(4)
    assert passed.returncode == 0, passed.stdout + passed.stderr
    assert final["required_baselines"] == {}


@pytest.mark.parametrize(
    "fault", ["search", "search-output", "download", "download-missing", "read", "json"]
)
def test_transient_history_failure_retries_the_newest_record(jobs, fault):
    run, _, _ = jobs
    run(0, "threshold")
    second, previous, _ = run(1, "threshold")
    assert second.returncode == 42
    result, resumed, _ = run(2, "skip", history_fault=fault, history_failures=1)
    assert result.returncode == 1, result.stdout + result.stderr
    assert resumed["retained"] == 2
    assert resumed["required_baselines"] == previous["required_baselines"]


@pytest.mark.parametrize(
    "problem",
    [
        "syntax",
        "deep-json",
        "null",
        "version",
        "outcomes",
        "baselines",
        "huge-baseline",
    ],
)
def test_unreadable_intermediate_history_blocks_older_green_records(jobs, problem):
    run, store, log = jobs
    run(0)
    (store / "tests/python/e2e/results/perf/grpc/result.json").unlink()
    result, _, _ = run(1, "threshold")
    assert result.returncode == 42
    manifest = store / "target/perf-job-retry/grpc-perf-e2e/1/grpc-python-http.json"
    original = manifest.read_text(encoding="utf-8")
    record = json.loads(original)
    if problem == "syntax":
        content = "{"
    elif problem == "deep-json":
        content = "[" * 10000 + "]" * 10000
    elif problem == "null":
        content = "null"
    else:
        if problem == "version":
            record["version"] = 1
        elif problem == "outcomes":
            record["outcomes"] = {}
        elif problem == "baselines":
            record["required_baselines"] = {}
        else:
            signature = next(iter(record["required_baselines"].values()))[0]
            next(iter(signature.values()))["baseline"] = 10**400
        content = json.dumps(record)
    manifest.write_text(content, encoding="utf-8")
    before = log.read_text()
    aborted, state, _ = run(3, "skip")
    assert aborted.returncode == 1, aborted.stdout + aborted.stderr
    assert state is None
    assert log.read_text() == before
    manifest.write_text(original, encoding="utf-8")
    recovered, final, _ = run(4)
    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    assert final["required_baselines"] == {}


@pytest.mark.parametrize("strict", ["non-strict", "strict"])
def test_xfail_cannot_hide_a_threshold_regression(jobs, strict):
    run, _, _ = jobs
    result, initial, _ = run(0, "threshold", xfail=strict)
    assert result.returncode == 42, result.stdout + result.stderr
    assert initial["outcomes"]["test_probe.py::test_candidate"] == "regression"
    assert initial["required_baselines"]
    skipped, resumed, _ = run(1, "skip", xfail=strict)
    assert skipped.returncode == 1, skipped.stdout + skipped.stderr
    assert resumed["required_baselines"] == initial["required_baselines"]
    passed, final, _ = run(2)
    assert passed.returncode == 0, passed.stdout + passed.stderr
    assert final["required_baselines"] == {}


@pytest.mark.parametrize(
    "mode", ["swallowed-xfail", "swallowed-skip", "swallowed-pass"]
)
def test_caught_threshold_failure_cannot_pass_or_skip(jobs, mode):
    run, _, _ = jobs
    result, initial, _ = run(0, mode, xfail="non-strict")
    assert result.returncode == 1, result.stdout + result.stderr
    assert initial["outcomes"]["test_probe.py::test_candidate"] == "failed"
    assert initial["required_baselines"]


def test_setup_xfail_does_not_clear_a_previous_regression(jobs):
    run, _, _ = jobs
    run(0, "threshold")
    result, resumed, _ = run(1, xfail="setup")
    assert result.returncode == 1, result.stdout + result.stderr
    assert resumed["required_baselines"]


def test_original_comparison_can_pass_with_a_non_strict_xfail_mark(jobs):
    run, _, _ = jobs
    run(0, "threshold")
    result, resumed, _ = run(1, xfail="non-strict")
    assert result.returncode == 0, result.stdout + result.stderr
    assert resumed["required_baselines"] == {}


def test_ordinary_xfail_without_a_baseline_miss_keeps_pytest_behavior(jobs):
    run, _, _ = jobs
    result, state, _ = run(0, "ordinary", xfail="non-strict")
    assert result.returncode == 0, result.stdout + result.stderr
    assert state["outcomes"]["test_probe.py::test_candidate"] == "skipped"
    assert state["required_baselines"] == {}


@pytest.mark.parametrize(
    "mode", ["ordinary", "mixed", "invalid", "setup", "teardown", "upload"]
)
def test_non_threshold_failures_do_not_request_job_retry(jobs, mode):
    run, _, _ = jobs
    result, manifest, _ = run(0, mode)
    assert result.returncode == 1, result.stdout + result.stderr
    if mode != "upload":
        assert "failed" in manifest["outcomes"].values()


@pytest.mark.parametrize(
    "mode,expected", [("threshold", 42), ("skip", 1), ("ordinary", 1)]
)
def test_retry_must_really_pass_the_failed_scenario(jobs, mode, expected):
    run, _, _ = jobs
    run(0, "threshold")
    result, manifest, _ = run(1, mode)
    assert result.returncode == expected, result.stdout + result.stderr
    assert manifest["retained"] == 2


@pytest.mark.parametrize(
    "problem",
    ["missing", "corrupt", "commit", "collection", "results", "version", "ownership"],
)
def test_unusable_manifest_cannot_skip_tests(jobs, problem):
    run, store, log = jobs
    run(0, "threshold")
    path = store / "target/perf-job-retry/grpc-perf-e2e/0/grpc-python-http.json"
    if problem == "missing":
        path.unlink()
    elif problem == "corrupt":
        path.write_text("null")
    elif problem == "results":
        (store / "tests/python/e2e/results/perf/grpc/result.json").unlink()
    elif problem in ("version", "ownership"):
        previous = json.loads(path.read_text(encoding="utf-8"))
        if problem == "version":
            previous["version"] = 1
        else:
            previous["result_owners"] = {previous["results"][0]: "another-scenario"}
        path.write_text(json.dumps(previous), encoding="utf-8")
    result, manifest, _ = run(
        1, source_change=problem == "commit", collection_change=problem == "collection"
    )
    if problem in ("corrupt", "version"):
        assert result.returncode == 1, result.stdout + result.stderr
        assert manifest is None
        assert log.read_text().splitlines().count("passed") == 1
        return
    assert result.returncode == 0, result.stdout + result.stderr
    assert manifest["retained"] == 0
    assert log.read_text().splitlines().count("passed") == 2


@pytest.mark.parametrize("initial_mode,expected", [("threshold", 1), ("pass", 0)])
@pytest.mark.parametrize("problem", ["missing", "corrupt"])
def test_missing_result_fallback_preserves_validated_failure_history(
    jobs, initial_mode, expected, problem
):
    run, store, _ = jobs
    run(0, initial_mode)
    artifact = store / "tests/python/e2e/results/perf/grpc/result.json"
    if problem == "missing":
        artifact.unlink()
    else:
        artifact.write_text("invalid JSON", encoding="utf-8")
    result, manifest, _ = run(1, "skip")
    assert result.returncode == expected, result.stdout + result.stderr
    assert manifest["retained"] == 0
    assert manifest["outcomes"]["test_probe.py::test_candidate"] == (
        "failed" if initial_mode == "threshold" else "skipped"
    )


def test_final_snapshot_error_reruns_only_the_affected_scenario(jobs):
    run, store, log = jobs
    options = dict(timestamped_results=True, write_candidate=True, write_last=True)
    first, initial, _ = run(0, "snapshot-error", **options)
    assert first.returncode == 3, first.stdout + first.stderr
    assert "final snapshot read failed" in first.stdout + first.stderr
    root = Path("tests/python/e2e/results/perf/grpc")
    assert (store / root / "last-0.json").is_file()
    assert len(initial["results"]) == 3
    second, resumed, work = run(1, **options)
    assert second.returncode == 0, second.stdout + second.stderr
    assert initial["outcomes"]["test_probe.py::test_last"] == "pending"
    assert resumed["retained"] == 2
    assert log.read_text().splitlines() == [
        "passed",
        "candidate",
        "measurement",
        "last",
        "last",
    ]
    assert set(resumed["results"]) == {
        *initial["results"],
        (root / "last-1.json").as_posix(),
    }
    assert all((work / path).is_file() for path in resumed["results"])
    assert not (work / root / "last-0.json").exists()


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("failure", ["permission", "missing"])
def test_final_directory_scan_error_reruns_the_affected_scenario(jobs, nested, failure):
    run, store, log = jobs
    options = dict(
        timestamped_results=True,
        write_candidate=True,
        write_last=True,
        suite="grpc-rust-grpc",
        backend_results=nested,
    )
    first, initial, _ = run(0, "threshold", scan_error=failure, **options)
    second, resumed, work = run(1, **options)
    assert second.returncode == 0, second.stdout + second.stderr
    # The failed scan must not leave a retained pass with a missing report.
    assert len(resumed["results"]) == 4
    assert first.returncode == 3, first.stdout + first.stderr
    assert "final snapshot directory scan failed" in first.stdout + first.stderr
    assert initial["outcomes"]["test_probe.py::test_last"] == "pending"
    assert initial["outcomes"]["test_probe.py::test_candidate"] == "regression"
    assert len(initial["results"]) == 2
    root = Path("tests/python/e2e/results/perf/grpc")
    assert len(list((store / root).rglob("*.json"))) == 5
    assert resumed["retained"] == 1
    assert log.read_text().splitlines().count("passed") == 1
    assert log.read_text().splitlines().count("last") == 2
    assert all((work / path).is_file() for path in resumed["results"])
    assert len(list((work / root).rglob("*.json"))) == 4
    assert not list((work / root).rglob("last-0.json"))


@pytest.mark.parametrize("phase", ["snapshot", "finish"])
@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "permission",
        pytest.param(
            "linux-permission",
            marks=pytest.mark.skipif(
                os.name != "posix" or os.geteuid() == 0,
                reason="real directory permissions require a non-root POSIX user",
            ),
        ),
    ],
)
@pytest.mark.parametrize("retry_mode", ["pass", "diagnostic", "skip"])
def test_persistent_result_fault_keeps_checkpoint_history(
    jobs, phase, fault, retry_mode
):
    run, store, log = jobs
    options = dict(
        timestamped_results=True,
        write_candidate=True,
        write_last=True,
        suite="grpc-rust-grpc",
    )
    first, initial, broken = run(
        0, "threshold", result_fault=fault, fault_phase=phase, **options
    )
    root = Path("tests/python/e2e/results/perf/grpc")
    if fault == "linux-permission":
        # Restore access only after the child has exited and saved its checkpoint.
        (broken / root).chmod(0o755)
    assert initial is not None, first.stdout + first.stderr
    expected_results = 2 if phase == "snapshot" else 3
    assert len(initial["results"]) == expected_results
    assert initial["required_baselines"]
    assert first.returncode == (3 if phase == "snapshot" else 42)
    if fault != "linux-permission":
        assert not (broken / root).exists()
    saved = broken / (root if fault == "linux-permission" else "displaced-results")
    assert len(list(saved.rglob("*.json"))) == 3
    assert not list((store / root).rglob("*.json"))

    recovered, resumed, work = run(1, retry_mode, **options)
    assert recovered.returncode == (0 if retry_mode == "pass" else 1), (
        recovered.stdout + recovered.stderr
    )
    assert resumed["retained"] == 0
    assert log.read_text().splitlines().count("passed") == 2
    assert len(list((work / root).rglob("*.json"))) == (
        3 if retry_mode == "skip" else 4
    )
    if retry_mode == "pass":
        assert resumed["required_baselines"] == {}
    else:
        assert resumed["required_baselines"] == initial["required_baselines"]
        repeated, checkpoint, _ = run(2, retry_mode, **options)
        assert repeated.returncode == 1, repeated.stdout + repeated.stderr
        assert checkpoint["required_baselines"] == initial["required_baselines"]
        passed, final, final_work = run(3, **options)
        assert passed.returncode == 0, passed.stdout + passed.stderr
        assert final["required_baselines"] == {}
        assert len(final["results"]) == 4
        assert len(list((final_work / root).rglob("*.json"))) == 4


@pytest.mark.parametrize("phase", ["snapshot", "finish"])
def test_native_missing_results_keeps_the_original_comparison(jobs, phase):
    run, _, _ = jobs
    options = dict(native_grpc=True, timestamped_results=True, write_last=True)
    first, initial, _ = run(0, result_fault="missing", fault_phase=phase, **options)
    assert first.returncode == (3 if phase == "snapshot" else 42)
    assert initial["required_baselines"]
    diagnostic, resumed, _ = run(1, warmup=False, **options)
    assert diagnostic.returncode == 1, diagnostic.stdout + diagnostic.stderr
    assert resumed["retained"] == 0
    assert resumed["required_baselines"] == initial["required_baselines"]
    passed, final, _ = run(2, native_ttft=100, **options)
    assert passed.returncode == 0, passed.stdout + passed.stderr
    assert final["required_baselines"] == {}


def test_interrupted_history_recovery_does_not_hide_the_original_regression(jobs):
    run, store, _ = jobs
    first, initial, _ = run(0, native_grpc=True)
    assert first.returncode == 42, first.stdout + first.stderr
    interrupted, state, _ = run(1, "interrupt-recovery", native_grpc=True)
    assert interrupted.returncode == 2, interrupted.stdout + interrupted.stderr
    assert "interrupted manifest download" in interrupted.stdout + interrupted.stderr
    diagnostic, resumed, _ = run(2, native_grpc=True, warmup=False)
    assert diagnostic.returncode == 1, diagnostic.stdout + diagnostic.stderr
    assert "Keeping failure history from attempt 0" in diagnostic.stdout
    assert "original baseline comparison has not passed" in diagnostic.stdout
    assert state is None
    assert not (
        store / "target/perf-job-retry/grpc-perf-e2e/1/grpc-python-http.json"
    ).exists()
    assert resumed["retained"] == 0
    assert resumed["required_baselines"] == initial["required_baselines"]


def test_interrupted_measurement_after_recovery_keeps_partial_checkpoint(jobs):
    run, _, log = jobs
    first, initial, _ = run(0, "threshold")
    assert first.returncode == 42
    interrupted, partial, _ = run(1, "interrupt-call")
    assert interrupted.returncode == 2, interrupted.stdout + interrupted.stderr
    assert partial["retained"] == 2
    assert partial["outcomes"]["test_probe.py::test_candidate"] == "pending"
    assert partial["required_baselines"] == initial["required_baselines"]
    diagnostic, resumed, _ = run(2, "diagnostic")
    assert diagnostic.returncode == 1, diagnostic.stdout + diagnostic.stderr
    assert "original baseline comparison has not passed" in diagnostic.stdout
    assert resumed["retained"] == 2
    assert log.read_text().splitlines().count("passed") == 1


def test_partial_result_restore_does_not_publish_stale_json(jobs):
    run, store, _ = jobs
    first, initial, _ = run(0, "threshold", timestamped_results=True)
    assert first.returncode == 42
    assert len(initial["results"]) == 2
    (store / initial["results"][1]).unlink()
    result, manifest, work = run(1, timestamped_results=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert manifest["retained"] == 0
    assert len(manifest["results"]) == 2
    assert all("/run-1/" in path for path in manifest["results"])
    assert not list((work / "tests/python/e2e/results/perf/grpc/run-0").glob("*.json"))


def test_restore_publication_failure_rolls_back_current_job_results(jobs):
    run, _, _ = jobs
    run(0, "threshold", timestamped_results=True)
    result, manifest, work = run(1, timestamped_results=True, promotion_failure=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert manifest["retained"] == 0
    old = work / "tests/python/e2e/results/perf/grpc/run-0"
    assert json.loads((old / "first.json").read_text(encoding="utf-8")) == {
        "current_job": True
    }
    assert not (old / "second.json").exists()
    assert len(manifest["results"]) == 2
    assert all("/run-1/" in path for path in manifest["results"])


def _steps(items):
    for item in items:
        if isinstance(item, dict):
            if "steps" in item:
                yield from _steps(item["steps"])
            else:
                yield item


def test_nightly_opt_in_keeps_infra_retry_and_only_retries_thresholds():
    pipeline = yaml.safe_load(
        (ROOT / ".buildkite/test-nightly.yml").read_text(encoding="utf-8")
    )
    opted = [
        step
        for step in _steps(pipeline["steps"])
        if "--perf-job-retry-suite" in str(step.get("command", ""))
    ]
    assert {step["key"] for step in opted} == {
        "grpc-perf-e2e",
        "router-policy-perf-e2e",
        "router-policy-pd-disagg-perf-e2e",
        "l1-encode-perf-e2e",
    }
    registry = yaml.safe_load(
        (ROOT / ".buildkite/ci_mirror_hardwares.yml").read_text(encoding="utf-8")
    )
    original = registry["x-hardware-retry"]
    for step in opted:
        retry = step["retry"]
        assert retry["manual"] == original["manual"]
        assert retry["automatic"] == [
            {"exit_status": 42, "limit": 1},
            *original["automatic"],
        ]


@pytest.mark.parametrize(
    "http,grpc,expected",
    [(0, 0, 0), (42, 0, 42), (0, 42, 42), (42, 42, 42), (42, 1, 1), (1, 42, 1)],
)
def test_grpc_job_preserves_ordinary_failures_across_sessions(http, grpc, expected):
    shell = shutil.which("bash")
    if sys.platform == "win32":
        shell = "C:/Program Files/Git/bin/bash.exe"
    if not shell or not Path(shell).exists():
        pytest.skip("bash is not installed")
    pipeline = yaml.safe_load(
        (ROOT / ".buildkite/test-nightly.yml").read_text(encoding="utf-8")
    )
    step = next(
        step for step in _steps(pipeline["steps"]) if step.get("key") == "grpc-perf-e2e"
    )
    stub = f"""python() {{
      case "$*" in
        *--perf-case=python_http*) return {http} ;;
        *--perf-case=rust_grpc*) return {grpc} ;;
        *) return 99 ;;
      esac
    }}
    """
    completed = subprocess.run(
        [shell, "-e", "-c", stub + step["command"].replace("$$", "$")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == expected, completed.stdout + completed.stderr


def test_sequential_backends_only_restore_their_own_results(jobs):
    run, store, _ = jobs
    http, _, _ = run(0, backend_results=True, write_candidate=True)
    rust, rust_initial, _ = run(
        0,
        "threshold",
        suite="grpc-rust-grpc",
        reuse_workspace=True,
        backend_results=True,
        write_candidate=True,
    )
    assert http.returncode == 0
    assert rust.returncode == 42
    (store / "target/perf-job-retry/grpc-perf-e2e/0/grpc-python-http.json").unlink()
    http_retry, _, _ = run(1, backend_results=True, write_candidate=True)
    rust_retry, _, work = run(
        1,
        suite="grpc-rust-grpc",
        reuse_workspace=True,
        backend_results=True,
        write_candidate=True,
    )
    assert http_retry.returncode == rust_retry.returncode == 0
    reports = list((work / "tests/python/e2e/results/perf/grpc").rglob("*.json"))
    assert len(reports) == 4
    assert all("/grpc-rust-grpc/" in path for path in rust_initial["results"])
    assert not list(
        (work / "tests/python/e2e/results/perf/grpc/grpc-python-http/run-0").glob(
            "*.json"
        )
    )


@pytest.mark.parametrize("missing_failed_report", [False, True])
def test_failed_teardown_does_not_restore_the_failed_scenarios_report(
    jobs, missing_failed_report
):
    run, store, _ = jobs
    first, initial, _ = run(0, "result-teardown", write_candidate=True)
    assert first.returncode == 1
    assert initial["outcomes"]["test_probe.py::test_candidate"] == "failed"
    assert (
        initial["result_owners"]["tests/python/e2e/results/perf/grpc/candidate-0.json"]
        == "test_probe.py::test_candidate"
    )
    if missing_failed_report:
        (store / "tests/python/e2e/results/perf/grpc/candidate-0.json").unlink()
    second, resumed, work = run(1, write_candidate=True)
    assert second.returncode == 0, second.stdout + second.stderr
    assert resumed["retained"] == 2
    assert not (work / "tests/python/e2e/results/perf/grpc/candidate-0.json").exists()
    assert len(list((work / "tests/python/e2e/results/perf/grpc").rglob("*.json"))) == 2


@pytest.mark.parametrize("mode", ["diagnostic", "different-baseline"])
@pytest.mark.parametrize("initial_mode", ["threshold", "teardown"])
def test_a_prior_regression_requires_the_original_comparison_to_pass(
    jobs, mode, initial_mode
):
    run, _, _ = jobs
    first, _, _ = run(0, initial_mode)
    assert first.returncode == (42 if initial_mode == "threshold" else 1)
    for attempt in (1, 2):
        retry, manifest, _ = run(attempt, mode)
        assert retry.returncode == 1, retry.stdout + retry.stderr
        assert manifest["outcomes"]["test_probe.py::test_candidate"] == "failed"
    passed, _, _ = run(3)
    assert passed.returncode == 0, passed.stdout + passed.stderr


def test_native_grpc_warmup_change_cannot_clear_the_original_regression(jobs):
    run, _, _ = jobs
    first, _, _ = run(0, native_grpc=True)
    assert first.returncode == 42, first.stdout + first.stderr
    diagnostic, manifest, _ = run(1, native_grpc=True, warmup=False)
    assert diagnostic.returncode == 1, diagnostic.stdout + diagnostic.stderr
    assert "original baseline comparison has not passed" in diagnostic.stdout
    assert manifest["outcomes"]["test_probe.py::test_candidate"] == "failed"


def test_native_cleanup_error_keeps_the_observed_threshold_failure(jobs):
    run, _, _ = jobs
    first, initial, _ = run(0, "cleanup", native_grpc=True)
    assert first.returncode == 1, first.stdout + first.stderr
    assert initial["required_baselines"]
    diagnostic, resumed, _ = run(1, native_grpc=True, warmup=False)
    assert diagnostic.returncode == 1, diagnostic.stdout + diagnostic.stderr
    assert resumed["required_baselines"] == initial["required_baselines"]
    passed, final, _ = run(2, native_grpc=True, native_ttft=100)
    assert passed.returncode == 0, passed.stdout + passed.stderr
    assert final["required_baselines"] == {}


@pytest.mark.parametrize("mode,expected", [("skip", 1), ("diagnostic", 1), ("pass", 0)])
def test_invalid_result_ownership_keeps_compatible_failure_history(
    jobs, mode, expected
):
    run, store, log = jobs
    _, initial, _ = run(0, "threshold")
    path = store / "target/perf-job-retry/grpc-perf-e2e/0/grpc-python-http.json"
    broken = json.loads(path.read_text(encoding="utf-8"))
    broken["result_owners"] = {broken["results"][0]: "unknown-scenario"}
    path.write_text(json.dumps(broken), encoding="utf-8")
    result, resumed, _ = run(1, mode)
    assert result.returncode == expected, result.stdout + result.stderr
    assert resumed["retained"] == 0
    assert log.read_text().splitlines().count("passed") == 2
    assert resumed["required_baselines"] == (
        {} if mode == "pass" else initial["required_baselines"]
    )


@pytest.mark.parametrize("mode,expected", [("skip", 1), ("diagnostic", 1), ("pass", 0)])
def test_missing_allocation_keeps_older_failure_history_without_restoring_results(
    jobs, mode, expected
):
    run, _, log = jobs
    _, initial, _ = run(0, "threshold", timestamped_results=True)
    # Allocation 1 never starts pytest, so there is no manifest to resume from.
    result, resumed, work = run(2, mode, timestamped_results=True)
    assert result.returncode == expected, result.stdout + result.stderr
    assert resumed["retained"] == 0
    assert log.read_text().splitlines().count("passed") == 2
    assert all("/run-2/" in path for path in resumed["results"])
    assert not list((work / "tests/python/e2e/results/perf/grpc/run-0").glob("*.json"))
    assert resumed["required_baselines"] == (
        {} if mode == "pass" else initial["required_baselines"]
    )


def test_native_grpc_gap_cannot_clear_a_regression_without_a_comparison(jobs):
    run, _, _ = jobs
    first, initial, _ = run(0, native_grpc=True)
    assert first.returncode == 42
    diagnostic, resumed, _ = run(2, native_grpc=True, warmup=False)
    assert diagnostic.returncode == 1, diagnostic.stdout + diagnostic.stderr
    assert resumed["retained"] == 0
    assert resumed["required_baselines"] == initial["required_baselines"]


def test_gap_history_uses_the_latest_compatible_record_without_reviving_old_failures(
    jobs,
):
    run, _, _ = jobs
    run(0, "threshold")
    resolved, _, _ = run(1)
    assert resolved.returncode == 0
    # Allocation 2 has no record; allocation 1 already resolved allocation 0.
    result, resumed, _ = run(3, "skip")
    assert result.returncode == 0, result.stdout + result.stderr
    assert resumed["retained"] == 0
    assert resumed["required_baselines"] == {}


def test_gap_history_does_not_reuse_another_commit(jobs):
    run, _, _ = jobs
    run(0, "threshold")
    result, resumed, _ = run(2, "skip", source_change=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert resumed["retained"] == 0
    assert resumed["required_baselines"] == {}
