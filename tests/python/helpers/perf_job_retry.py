"""Resume opted-in Buildkite performance sessions on a new job allocation.

Load explicitly with ``-p tests.python.helpers.perf_job_retry`` and give each
pytest invocation in a step a unique ``--perf-job-retry-suite`` name.
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from tests.python.e2e.perf.baseline import (
    BaselineConfig,
    BaselineRegression,
    _job_retry_check_observer,
)

RETRY_EXIT_STATUS = 42
_OUTCOMES = {"pending", "passed", "skipped", "regression", "failed"}
_RESULT_SUITES = {
    "grpc-python-http": "grpc",
    "grpc-rust-grpc": "grpc",
    "router-policy-merge": "router_policy",
    "router-policy-pd": "router_policy",
    "l1-encode": "l1_encode",
}


class _MissingHistory(Exception):
    """A successful artifact search confirmed that this record is absent."""


class _IncompatibleHistory(Exception):
    """A valid record belongs to a different invocation."""


class _UnreadableHistory(Exception):
    """A potentially newer record could not be read and trusted."""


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
        self.history_ready = False
        self.collected = []
        self.outcomes = {}
        self.phases = {}
        self.retained = 0
        self.result_owners = {}
        self.required_baselines = {}
        self.comparisons = {}
        self.previous_mode = os.environ.get("ROUTER_PERF_JOB_RETRY")
        os.environ["ROUTER_PERF_JOB_RETRY"] = "1"

    def _agent(self, *args):
        result = subprocess.run(
            ["buildkite-agent", "artifact", *args],
            cwd=self.root,
            check=True,
            stdout=subprocess.PIPE if args[0] == "search" else None,
            text=True,
        )
        return result.stdout

    def _load_history(self, attempt):
        relative = self.directory / str(attempt) / self.filename
        confirmed = False
        failure = None
        for number in range(1, 4):
            try:
                if not confirmed:
                    matches = self._agent(
                        "search",
                        relative.as_posix(),
                        "--step",
                        self.identity["BUILDKITE_STEP_KEY"],
                        "--build",
                        self.identity["BUILDKITE_BUILD_ID"],
                        "--include-retried-jobs",
                        "--allow-empty-results",
                        "--format",
                        "%p|",
                    )
                    if not isinstance(matches, str):
                        raise ValueError("invalid artifact search response")
                    if not matches.strip():
                        raise _MissingHistory(f"no manifest for attempt {attempt}")
                    if any(
                        path != relative.as_posix()
                        for path in matches.strip().rstrip("|").split("|")
                    ):
                        raise ValueError("unexpected manifest path in artifact search")
                    confirmed = True
                return self._read_history(attempt)
            except (
                OSError,
                ValueError,
                TypeError,
                OverflowError,
                RecursionError,
                subprocess.CalledProcessError,
            ) as exc:
                failure = exc
                print(f"[perf-retry] History read {number}/3 failed: {exc}")
        raise _UnreadableHistory(
            f"cannot safely read retry history for attempt {attempt}: {failure}"
        ) from failure

    def _read_history(self, attempt):
        relative = self.directory / str(attempt) / self.filename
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
        if not isinstance(previous, dict) or previous.get("version") != 2:
            raise ValueError("invalid or unsupported retry history")
        nodes = previous.get("collected")
        identity = previous.get("identity")
        if (
            not isinstance(nodes, list)
            or any(not isinstance(node, str) for node in nodes)
            or not isinstance(identity, dict)
            or set(identity) != set(self.identity)
            or not isinstance(identity.get("args"), list)
            or any(not isinstance(arg, str) for arg in identity["args"])
            or any(
                not isinstance(identity[key], str) or not identity[key]
                for key in self.identity
                if key != "args"
            )
            or previous.get("attempt") != attempt
            or not isinstance(previous.get("job_id"), str)
            or not previous["job_id"]
            or not isinstance(previous.get("outcomes"), dict)
            or set(previous["outcomes"]) != set(nodes)
            or any(value not in _OUTCOMES for value in previous["outcomes"].values())
        ):
            raise ValueError("retry manifest does not match this pytest session")
        required = previous.get("required_baselines")
        if not isinstance(required, dict) or not set(required) <= set(nodes):
            raise ValueError("retry manifest has invalid baseline history")
        for nodeid, signatures in required.items():
            if (
                previous["outcomes"][nodeid] in ("passed", "skipped")
                or not isinstance(signatures, list)
                or not signatures
            ):
                raise ValueError("invalid unresolved performance baseline")
            for signature in signatures:
                # An empty signature represents a directly raised regression
                # whose original comparison is unknown; it cannot clear green.
                if not isinstance(signature, dict):
                    raise ValueError("invalid performance baseline signature")
                BaselineConfig.from_case(
                    {"baseline_metrics": signature}, where="retry manifest"
                )
        if any(
            outcome == "regression" and nodeid not in required
            for nodeid, outcome in previous["outcomes"].items()
        ):
            raise ValueError("missing original performance baseline")
        if identity != self.identity or nodes != self.collected:
            raise _IncompatibleHistory("retry history belongs to another invocation")
        return previous

    def _remember_history(self, previous):
        # Failure history is independent of result ownership/downloads. Keep it
        # even when result restoration forces the complete selection to run.
        self.required_baselines = copy.deepcopy(previous["required_baselines"])
        self.previous = previous

    def _recover_earlier_history(self):
        # A missing allocation may never have run pytest, but it may also have
        # stopped after partial execution. Older history constrains failures;
        # it does not authorize retaining passes or restoring older results.
        for attempt in range(self.attempt - 2, -1, -1):
            try:
                previous = self._load_history(attempt)
            except (_MissingHistory, _IncompatibleHistory):
                continue
            self._remember_history(previous)
            print(
                f"[perf-retry] Keeping failure history from attempt {attempt}; "
                "running the complete selection without restoring its results."
            )
            return

    def _restore(self):
        previous = self._load_history(self.attempt - 1)
        self._remember_history(previous)
        owners = previous.get("result_owners")
        if (
            not isinstance(previous.get("results"), list)
            or not isinstance(owners, dict)
            or set(owners) != set(previous["results"])
            or any(owner not in self.collected for owner in owners.values())
        ):
            raise ValueError("retry manifest has invalid result ownership")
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
        results = [
            path
            for path in previous["results"]
            if previous["outcomes"][owners[path]] == "passed"
        ]
        with tempfile.TemporaryDirectory(prefix="router-perf-results-") as temporary:
            staged = Path(temporary)
            for path in results:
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
                for path in results:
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
        self.result_owners.update({path: owners[path] for path in results})
        return previous

    def _result_snapshot(self):
        result_root = self.root / self.results_prefix
        try:
            result_root.stat()
        except FileNotFoundError:
            # The first scenario may not have created any results yet.
            return {}

        def scan_error(error):
            # A partial scan cannot establish which results this scenario owns.
            raise error

        snapshot = {}
        for directory, _, filenames in os.walk(result_root, onerror=scan_error):
            for filename in filenames:
                path = Path(directory) / filename
                if path.match("*.json") and path.is_file() and not path.is_symlink():
                    status = path.stat()
                    snapshot[path.relative_to(self.root).as_posix()] = (
                        status.st_mtime_ns,
                        status.st_ino,
                        path.read_bytes(),
                    )
        return snapshot

    def _record_comparison(self, nodeid, comparison):
        signature = {
            path: {
                "baseline": metric["baseline"],
                "direction": metric["direction"],
                "improvement_pct": metric["required_improvement_pct"],
                "allow_equal": metric["allow_equal"],
            }
            for path, metric in comparison["metrics"].items()
        }
        self.comparisons[nodeid].append((signature, comparison["passed"]))
        if any(
            metric["actual"] is not None and not metric["passed"]
            for metric in comparison["metrics"].values()
        ):
            # Cleanup inside the call can replace BaselineRegression with an
            # ordinary error. Preserve the observed threshold failure now.
            self.required_baselines.setdefault(nodeid, [signature])

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item, nextitem):
        before = self._result_snapshot()
        self.comparisons[item.nodeid] = []
        try:
            return (yield)
        finally:
            try:
                for path, fingerprint in self._result_snapshot().items():
                    if before.get(path) != fingerprint:
                        self.result_owners[path] = item.nodeid
            except BaseException:
                # Teardown may already have reported a pass. Without its final
                # snapshot we cannot safely retain this scenario's results.
                self.outcomes[item.nodeid] = "pending"
                raise

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_call(self, item):
        observer = _job_retry_check_observer.set(
            lambda comparison: self._record_comparison(item.nodeid, comparison)
        )
        try:
            return (yield)
        finally:
            _job_retry_check_observer.reset(observer)

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, session, config, items):
        self.collected = [item.nodeid for item in items]
        self.outcomes = dict.fromkeys(self.collected, "pending")
        if self.attempt and self.collected:
            try:
                self._resume(config, items)
            except _UnreadableHistory as exc:
                pytest.exit(str(exc), returncode=1)
        self.history_ready = True

    def _resume(self, config, items):
        try:
            self.previous = self._restore()
        except (
            _MissingHistory,
            _IncompatibleHistory,
            OSError,
            ValueError,
            TypeError,
            subprocess.CalledProcessError,
        ) as exc:
            print(
                f"[perf-retry] Cannot resume ({exc}); running the complete selection."
            )
            if self.previous is None:
                self._recover_earlier_history()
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

    def _original_baselines_passed(self, nodeid):
        checks = self.comparisons.get(nodeid, [])
        return all(
            any(passed and signature == original for signature, passed in checks)
            for original in self.required_baselines.get(nodeid, [])
        )

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_makereport(self, item, call):
        report = yield
        regression = (
            call.when == "call"
            and call.excinfo is not None
            and isinstance(call.excinfo.value, BaselineRegression)
            and call.excinfo.value.is_threshold_regression
        )
        if (
            call.when == "call"
            and (report.passed or report.skipped)
            and (regression or not self._original_baselines_passed(item.nodeid))
        ):
            report.outcome = "failed"
            if hasattr(report, "wasxfail"):
                del report.wasxfail
            report.longrepr = (
                str(call.excinfo.value)
                if regression
                else (
                    f"{item.nodeid}: original baseline comparison has not passed; "
                    "diagnostic or changed-baseline runs cannot clear it."
                )
            )
        report.user_properties.append(("router_performance_regression", regression))
        return report

    def pytest_runtest_logreport(self, report):
        if report.nodeid not in self.outcomes:
            return
        phases = self.phases.setdefault(report.nodeid, {})
        regression = ("router_performance_regression", True) in report.user_properties
        phases[report.when] = "regression" if regression else report.outcome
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
                or not self._original_baselines_passed(report.nodeid)
                else "skipped"
            )
        elif phases.get("call") == "passed":
            outcome = "passed"
        else:
            outcome = "pending"
        checks = self.comparisons.get(report.nodeid, [])
        if "regression" in phases.values():
            signatures = [signature for signature, passed in checks if not passed]
            self.required_baselines.setdefault(report.nodeid, signatures or [{}])
        elif outcome == "passed":
            self.required_baselines.pop(report.nodeid, None)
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
        if not self.history_ready:
            # An empty checkpoint would hide earlier unresolved regressions.
            print("[perf-retry] History recovery incomplete, skipping retry manifest.")
            return
        # Ownership is recorded when the scenario runs. Keep that ledger even
        # when results later disappear; restore validates artifact availability.
        results = sorted(self.result_owners)
        manifest = {
            "version": 2,
            "identity": self.identity,
            "attempt": self.attempt,
            "job_id": os.environ["BUILDKITE_JOB_ID"],
            "collected": self.collected,
            "outcomes": self.outcomes,
            "retained": self.retained,
            "results": results,
            "result_owners": {path: self.result_owners[path] for path in results},
            "required_baselines": self.required_baselines,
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
