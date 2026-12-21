"""Resume opted-in Buildkite performance sessions on a new job allocation.

Load explicitly with ``-p tests.python.helpers.perf_job_retry`` and give each
pytest invocation in a step a unique ``--perf-job-retry-suite`` name.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from tests.python.e2e.perf.baseline import BaselineRegression

RETRY_EXIT_STATUS = 42
_OUTCOMES = {"pending", "passed", "skipped", "regression", "failed"}
_RESULT_SUITES = {
    "grpc-python-http": "grpc",
    "grpc-rust-grpc": "grpc",
    "router-policy-merge": "router_policy",
    "router-policy-pd": "router_policy",
    "l1-encode": "l1_encode",
}


def pytest_addoption(parser):
    parser.addoption(
        "--perf-job-retry-suite",
        choices=tuple(_RESULT_SUITES),
        help="Buildkite performance session ID",
    )


def pytest_configure(config):
    suite = config.getoption("perf_job_retry_suite")
    if not suite:
        return
    if config.getoption("numprocesses", default=0):
        raise pytest.UsageError("performance job retry requires serial pytest")
    required = ("BUILDKITE_BUILD_ID", "BUILDKITE_COMMIT", "BUILDKITE_STEP_KEY")
    if os.environ.get("BUILDKITE") != "true" or not all(
        os.environ.get(key) for key in (*required, "BUILDKITE_JOB_ID")
    ):
        raise pytest.UsageError("performance job retry requires a Buildkite job")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", suite):
        raise pytest.UsageError("invalid performance retry suite ID")
    step = os.environ["BUILDKITE_STEP_KEY"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", step):
        raise pytest.UsageError("performance job retry requires a simple step key")
    try:
        attempt = int(os.environ.get("BUILDKITE_RETRY_COUNT", "0"))
        if attempt < 0:
            raise ValueError
    except ValueError as exc:
        raise pytest.UsageError("invalid BUILDKITE_RETRY_COUNT") from exc
    identity = {key: os.environ[key] for key in required}
    identity.update(suite=suite, args=list(config.invocation_params.args))
    plugin = _RetrySession(config, identity, attempt)
    config.pluginmanager.register(plugin, "router-perf-job-retry")


class _RetrySession:
    def __init__(self, config, identity, attempt):
        self.config = config
        self.identity = identity
        self.attempt = attempt
        self.root = Path(config.rootpath)
        self.directory = Path("target/perf-job-retry") / identity["BUILDKITE_STEP_KEY"]
        self.filename = f"{identity['suite']}.json"
        self.results_prefix = (
            "tests/python/e2e/results/perf/" + _RESULT_SUITES[identity["suite"]] + "/"
        )
        self.previous = None
        self.collected = []
        self.outcomes = {}
        self.phases = {}
        self.retained = 0
        self.previous_mode = os.environ.get("ROUTER_PERF_JOB_RETRY")
        os.environ["ROUTER_PERF_JOB_RETRY"] = "1"

    def _agent(self, *args):
        subprocess.run(
            ["buildkite-agent", "artifact", *args], cwd=self.root, check=True
        )

    def _restore(self):
        relative = self.directory / str(self.attempt - 1) / self.filename
        with tempfile.TemporaryDirectory(prefix="router-perf-retry-") as temporary:
            self._agent(
                "download",
                relative.as_posix(),
                temporary,
                "--step",
                self.identity["BUILDKITE_STEP_KEY"],
                "--build",
                self.identity["BUILDKITE_BUILD_ID"],
                "--include-retried-jobs",
            )
            previous = json.loads(
                (Path(temporary) / relative).read_text(encoding="utf-8")
            )
        if (
            not isinstance(previous, dict)
            or previous.get("version") != 1
            or previous.get("identity") != self.identity
            or previous.get("attempt") != self.attempt - 1
            or not isinstance(previous.get("job_id"), str)
            or not previous["job_id"]
            or previous.get("collected") != self.collected
            or not isinstance(previous.get("outcomes"), dict)
            or set(previous["outcomes"]) != set(self.collected)
            or any(value not in _OUTCOMES for value in previous["outcomes"].values())
            or not isinstance(previous.get("results"), list)
        ):
            raise ValueError("retry manifest does not match this pytest session")
        # Validated outcomes remain authoritative even if result restoration
        # forces full selection. In particular, a prior failure cannot skip green.
        self.previous = previous
        # Carry earlier dashboard results into this attempt's artifact upload.
        # Exact paths are restricted to the performance JSON tree; never restore
        # executable files or download artifacts from another step/build.
        seen = set()
        for path in previous.get("results", []):
            if (
                not isinstance(path, str)
                or ".." in Path(path).parts
                or not path.startswith(self.results_prefix)
                or not path.endswith(".json")
                or "\\" in path
                or path in seen
            ):
                raise ValueError("invalid performance result path")
            seen.add(path)
        with tempfile.TemporaryDirectory(prefix="router-perf-results-") as temporary:
            staged = Path(temporary)
            for path in previous["results"]:
                self._agent(
                    "download",
                    path,
                    temporary,
                    "--step",
                    previous["job_id"],
                    "--build",
                    self.identity["BUILDKITE_BUILD_ID"],
                    "--include-retried-jobs",
                )
                source = staged / path
                if (
                    not source.is_file()
                    or source.is_symlink()
                    or not source.resolve().is_relative_to(staged.resolve())
                ):
                    raise ValueError("missing or unsafe restored performance result")
                if not isinstance(json.loads(source.read_text(encoding="utf-8")), dict):
                    raise ValueError("invalid restored performance result")
            # Publish only after every download succeeds. Roll back publication
            # errors as well, preserving any results already present in this job.
            originals = {}
            try:
                for path in previous["results"]:
                    destination = self.root / path
                    originals[destination] = (
                        destination.read_bytes() if destination.exists() else None
                    )
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(staged / path, destination)
            except OSError:
                try:
                    for destination, content in originals.items():
                        if content is None:
                            destination.unlink(missing_ok=True)
                        else:
                            destination.write_bytes(content)
                except OSError as rollback:
                    raise RuntimeError(
                        "performance result restoration could not be rolled back"
                    ) from rollback
                raise
        return previous

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, session, config, items):
        self.collected = [item.nodeid for item in items]
        self.outcomes = dict.fromkeys(self.collected, "pending")
        if not self.attempt or not self.collected:
            return
        try:
            self.previous = self._restore()
        except (OSError, ValueError, TypeError, subprocess.CalledProcessError) as exc:
            print(
                f"[perf-retry] Cannot resume ({exc}); running the complete selection."
            )
            return
        self.outcomes.update(self.previous["outcomes"])
        retained, remaining = [], []
        for item in items:
            if self.outcomes[item.nodeid] in ("passed", "skipped"):
                retained.append(item)
            else:
                remaining.append(item)
                self.outcomes[item.nodeid] = "pending"
        self.retained = len(retained)
        items[:] = remaining
        config.hook.pytest_deselected(items=retained)
        print(
            f"[perf-retry] Retained {self.retained}; running {len(remaining)} scenarios."
        )

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_makereport(self, item, call):
        report = yield
        regression = (
            call.when == "call"
            and call.excinfo is not None
            and isinstance(call.excinfo.value, BaselineRegression)
            and call.excinfo.value.is_threshold_regression
        )
        report.user_properties.append(("router_performance_regression", regression))
        return report

    def pytest_runtest_logreport(self, report):
        if report.nodeid not in self.outcomes:
            return
        phases = self.phases.setdefault(report.nodeid, {})
        regression = ("router_performance_regression", True) in report.user_properties
        phases[report.when] = (
            "regression" if report.failed and regression else report.outcome
        )
        if report.when != "teardown":
            return
        if "failed" in phases.values():
            outcome = "failed"
        elif "regression" in phases.values():
            outcome = "regression"
        elif "skipped" in phases.values():
            # A prior failure must actually pass; a readiness skip or xfail on
            # the next allocation cannot turn a regression into a green job.
            previous = (
                self.previous["outcomes"].get(report.nodeid) if self.previous else None
            )
            outcome = (
                "failed"
                if previous in {"failed", "regression", "pending"}
                else "skipped"
            )
        elif phases.get("call") == "passed":
            outcome = "passed"
        else:
            outcome = "pending"
        self.outcomes[report.nodeid] = outcome

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session, exitstatus):
        outcomes = list(self.outcomes.values())
        if exitstatus == pytest.ExitCode.OK and {
            "pending",
            "failed",
            "regression",
        } & set(outcomes):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
        regressions = outcomes.count("regression")
        if (
            exitstatus == pytest.ExitCode.TESTS_FAILED
            and regressions
            and session.testsfailed == regressions
            and not ({"failed", "pending"} & set(outcomes))
        ):
            session.exitstatus = RETRY_EXIT_STATUS
        elif (
            exitstatus == pytest.ExitCode.NO_TESTS_COLLECTED
            and self.retained
            and self.retained == len(self.collected)
        ):
            session.exitstatus = pytest.ExitCode.OK
        result_root = self.root / self.results_prefix
        results = sorted(
            path.relative_to(self.root).as_posix()
            for path in result_root.rglob("*.json")
            if path.is_file() and not path.is_symlink()
        )
        manifest = {
            "version": 1,
            "identity": self.identity,
            "attempt": self.attempt,
            "job_id": os.environ["BUILDKITE_JOB_ID"],
            "collected": self.collected,
            "outcomes": self.outcomes,
            "retained": self.retained,
            "results": results,
            "exit_status": int(session.exitstatus),
        }
        relative = self.directory / str(self.attempt) / self.filename
        path = self.root / relative
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            temporary.replace(path)
            self._agent("upload", relative.as_posix())
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"[perf-retry] Cannot publish retry manifest: {exc}")
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_unconfigure(self, config):
        if self.previous_mode is None:
            os.environ.pop("ROUTER_PERF_JOB_RETRY", None)
        else:
            os.environ["ROUTER_PERF_JOB_RETRY"] = self.previous_mode
