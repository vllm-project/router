"""CPU Python jobs retain diagnostics and cover release, timing, and GDB cases."""

import os
from pathlib import Path
import queue
import shlex
import shutil
import subprocess
from unittest.mock import Mock
import xml.etree.ElementTree as ET

import pytest
import yaml

from tests.python.e2e.reliability.request_pause import RequestPause


pytestmark = [pytest.mark.ready, pytest.mark.cpu]
ROOT = Path(__file__).resolve().parents[3]


def write_command(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env bash\nset -eu\n" + body)
    path.chmod(0o755)


def bash_executable():
    bash = os.environ.get("TEST_BASH") or shutil.which("bash")
    if not bash:
        pytest.skip("bash is required to execute the CI job")
    return bash


@pytest.mark.parametrize(
    "pipeline,failed_stage",
    [
        (pipeline, phase)
        for pipeline in ("test-ready.yml", "test-nightly.yml")
        for phase in (
            None,
            "python_dependencies",
            "unit_tests",
            "dependencies",
            "release_tests",
            "timing_tests",
            "build",
            "gdb_tests",
            "mooncake_tests",
            "mooncake_timing_tests",
        )
        if pipeline == "test-ready.yml"
        or phase not in ("mooncake_tests", "mooncake_timing_tests")
    ],
)
def test_job_propagates_failures_and_removes_old_evidence(
    tmp_path, failed_stage, pipeline
):
    bash = bash_executable()
    evidence = tmp_path / "kv-reliability"
    config = yaml.safe_load(
        (ROOT / ".buildkite" / pipeline).read_text(encoding="utf-8")
    )
    job = next(
        step
        for group in config["steps"]
        for step in group.get("steps", [])
        if step.get("label") == ":python: Python Tests"
    )
    assert not any(
        step.get("key") == "kv-reliability-ready"
        for group in config["steps"]
        for step in group.get("steps", [])
    ), "Reliability must remain in the existing Python job"
    assert job["timeout_in_minutes"] == (30 if pipeline == "test-ready.yml" else 25)
    assert job["env"]["KV_RELIABILITY_ARTIFACTS"] == "1"
    docker = job["plugins"][0]["docker#v5.11.0"]
    assert docker["mount-buildkite-agent"] is True
    assert "SYS_PTRACE" in docker["add-caps"]
    assert (
        "/tmp/kv-reliability-$BUILDKITE_BUILD_ID:/tmp/kv-reliability"
        in docker["volumes"]
    )
    assert docker["command"][:2] == ["bash", "-c"]
    script = docker["command"][2]
    assert sum(line.lstrip().startswith("pytest ") for line in script.splitlines()) == (
        6 if pipeline == "test-ready.yml" else 4
    )
    coverage = pipeline == "test-nightly.yml"
    assert job["artifact_paths"] == (["coverage.xml"] if coverage else []) + [
        "/tmp/kv-reliability-$BUILDKITE_BUILD_ID/**/*"
    ]
    script = script.replace("/tmp/kv-reliability", str(evidence))
    scripts = tmp_path / ".buildkite/scripts"
    scripts.mkdir(parents=True)
    setup = (ROOT / ".buildkite/scripts/setup_kv_reliability.sh").read_text()
    (scripts / "setup_kv_reliability.sh").write_text(
        setup.replace("/tmp/kv-reliability", str(evidence))
    )
    (scripts / "install_packages.sh").write_text(
        'printf "dependencies:%s\\n" "$1" >> "$ACC_TRACE"\n'
        'if [ "$1:$ACC_FAILURE_STAGE" = python:python_dependencies ]; then return 30; fi\n'
        'if [ "$1:$ACC_FAILURE_STAGE" = python-acc:dependencies ]; then return 31; fi\n'
    )
    commands = tmp_path / "commands"
    commands.mkdir()
    write_command(tmp_path / "target/release/vllm-router", "exit 99\n")
    write_command(
        commands / "cargo",
        """
printf 'cargo:%s\n' "$*" >> "$ACC_TRACE"
if [ "$ACC_FAILURE_STAGE" = build ]; then exit 32; fi
mkdir -p target/debug
printf '#!/bin/sh\nexit 99\n' > target/debug/vllm-router
chmod +x target/debug/vllm-router
""",
    )
    write_command(
        commands / "pytest",
        """
{
  printf 'pytest:'
  printf '%q ' "$@"
  printf '\n'
} >> "$ACC_TRACE"
if [[ "$*" == *--ignore=tests/python/e2e* ]]; then
  if [[ "$*" == *--cov=vllm_router* ]]; then printf '<coverage />' > coverage.xml; fi
  if [ "$ACC_FAILURE_STAGE" = unit_tests ]; then exit 34; fi
  exit 0
fi
case "$*" in
  *'not requires_gdb and not timing_sensitive'*) phase=release ;;
  *'timing_sensitive and not requires_gdb'*) phase=timing ;;
  *'-m requires_gdb'*) phase=gdb ;;
  *'-k not test_last_worker_detach_retains_only_within_idle_ttl'*) phase=mooncake ;;
  *'-k test_last_worker_detach_retains_only_within_idle_ttl'*) phase=mooncake-timing ;;
  *) exit 98 ;;
esac
printf 'router:%s:%s\n' "$phase" "$ROUTER_BIN" >> "$ACC_TRACE"
report=""
for argument in "$@"; do
  case "$argument" in --junitxml=*) report="${argument#--junitxml=}" ;; esac
done
if [ -z "$report" ]; then exit 97; fi
mkdir -p "$(dirname "$report")"
printf '<testsuite name="%s" />' "$phase" > "$report"
mkdir -p "$ACC_ARTIFACT_DIR/$phase"
printf 'current run' > "$ACC_ARTIFACT_DIR/$phase/router.log"
chmod 600 "$ACC_ARTIFACT_DIR/$phase/router.log"
ln -s /workdir/unavailable "$ACC_ARTIFACT_DIR/$phase/current"
ln -s "$ACC_EXTERNAL_DIR" "$ACC_ARTIFACT_DIR/$phase/external"
if [ "$ACC_FAILURE_STAGE:$phase" = release_tests:release ]; then exit 33; fi
if [ "$ACC_FAILURE_STAGE:$phase" = timing_tests:timing ]; then exit 35; fi
if [ "$ACC_FAILURE_STAGE:$phase" = gdb_tests:gdb ]; then exit 36; fi
if [ "$ACC_FAILURE_STAGE:$phase" = mooncake_tests:mooncake ]; then exit 37; fi
if [ "$ACC_FAILURE_STAGE:$phase" = mooncake_timing_tests:mooncake-timing ]; then exit 38; fi
""",
    )
    evidence.mkdir(parents=True)
    (evidence / "old-success.log").write_text("previous run")
    outside = tmp_path / "external"
    outside.mkdir()
    outside_log = outside / "private.log"
    outside_log.write_text("outside the diagnostic directory")
    outside_log.chmod(0o600)
    trace = tmp_path / "commands.log"
    environment = dict(os.environ)
    environment.update(
        PATH=str(commands) + os.pathsep + environment["PATH"],
        ACC_TRACE=str(trace),
        ACC_FAILURE_STAGE=failed_stage or "none",
        ACC_EXTERNAL_DIR=str(outside),
        ACC_ARTIFACT_DIR=str(evidence),
    )
    result = subprocess.run(
        [bash, "-c", script],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert (
        result.returncode
        == {
            None: 0,
            "python_dependencies": 30,
            "unit_tests": 34,
            "dependencies": 31,
            "release_tests": 33,
            "timing_tests": 35,
            "build": 32,
            "gdb_tests": 36,
            "mooncake_tests": 37,
            "mooncake_timing_tests": 38,
        }[failed_stage]
    ), result.stderr
    assert outside_log.read_text() == "outside the diagnostic directory"
    assert outside_log.stat().st_mode & 0o077 == 0
    paths = list(evidence.rglob("*"))
    assert not any(path.is_symlink() for path in paths)
    contents = {
        path.relative_to(evidence).as_posix(): path.read_bytes()
        for path in paths
        if path.is_file()
    }
    calls = trace.read_text().splitlines()
    assert calls[0] == "dependencies:python"
    pytest_calls = [
        shlex.split(line[len("pytest:") :])
        for line in calls
        if line.startswith("pytest:")
    ]
    unit_calls = [args for args in pytest_calls if "--ignore=tests/python/e2e" in args]
    if failed_stage == "python_dependencies":
        assert not unit_calls
    else:
        expected = [
            "tests/python/",
            "-v",
            "--ignore=tests/python/e2e",
            "-m",
            "ready and cpu",
        ]
        if coverage:
            expected += ["--cov=vllm_router", "--cov-report=xml", "--cov-report=term"]
        assert unit_calls == [expected]
    assert (tmp_path / "coverage.xml").exists() == (
        coverage and failed_stage != "python_dependencies"
    )
    count = {
        None: 3,
        "python_dependencies": 0,
        "unit_tests": 0,
        "dependencies": 0,
        "release_tests": 1,
        "timing_tests": 2,
        "build": 2,
        "gdb_tests": 3,
        "mooncake_tests": 3,
        "mooncake_timing_tests": 3,
    }[failed_stage]
    acceptance = [
        args for args in pytest_calls if "tests/python/e2e/reliability" in args
    ]
    assert len(acceptance) == count
    expected_selectors = [
        "not requires_gdb and not timing_sensitive",
        "timing_sensitive and not requires_gdb",
        "requires_gdb",
    ]
    for index, args in enumerate(acceptance):
        assert "--confcutdir=tests/python/e2e" in args
        assert sorted(arg for arg in args if arg.startswith("tests/")) == [
            "tests/python/e2e/function/observability",
            "tests/python/e2e/reliability",
        ]
        assert args[args.index("-m") + 1] == expected_selectors[index]
        assert "-k" not in args
        assert ("-n" in args) == (index == 0)
        if index == 0:
            assert args[args.index("-n") + 1] == "4"
        phase_dir = evidence / ["release", "timing", "gdb"][index]
        assert f"--basetemp={phase_dir}" in args, f"Observed pytest arguments: {args!r}"
        assert f"--junitxml={phase_dir / 'junit.xml'}" in args
    expected_phases = ["release", "timing", "gdb"][:count]
    mooncake_calls = [
        args
        for args in pytest_calls
        if "tests/python/e2e/function/mooncake_store/test_mooncake_store.py" in args
    ]
    mooncake_count = (
        {None: 2, "mooncake_tests": 1, "mooncake_timing_tests": 2}.get(failed_stage, 0)
        if pipeline == "test-ready.yml"
        else 0
    )
    assert len(mooncake_calls) == mooncake_count
    for index, args in enumerate(mooncake_calls):
        assert args[args.index("-m") + 1] == "ready and cpu"
        test_name = "test_last_worker_detach_retains_only_within_idle_ttl"
        assert args[args.index("-k") + 1] == (
            f"not {test_name}" if index == 0 else test_name
        )
        assert "--confcutdir=tests/python/e2e/function/mooncake_store" in args
        assert ("-n" in args) == (index == 0)
        if index == 0:
            assert args[args.index("-n") + 1] == "4"
    expected_phases += ["mooncake", "mooncake-timing"][:mooncake_count]
    assert set(contents) == {
        f"{phase}/{filename}"
        for phase in expected_phases
        for filename in ("router.log", "junit.xml")
    }
    for phase in expected_phases:
        assert contents[f"{phase}/router.log"] == b"current run"
        assert ET.fromstring(contents[f"{phase}/junit.xml"]).get("name") == phase
    assert all(path.stat().st_mode & 0o044 == 0o044 for path in paths if path.is_file())
    assert [line for line in calls if line.startswith("router:")] == [
        f"router:{phase}:{tmp_path / 'target' / ('debug' if phase == 'gdb' or phase.startswith('mooncake') else 'release') / 'vllm-router'}"
        for phase in expected_phases
    ]
    assert [line for line in calls if line.startswith("cargo:")] == (
        ["cargo:build --bin vllm-router"]
        if failed_stage
        in (None, "build", "gdb_tests", "mooncake_tests", "mooncake_timing_tests")
        else []
    )
    if failed_stage in (
        None,
        "build",
        "gdb_tests",
        "mooncake_tests",
        "mooncake_timing_tests",
    ):
        assert calls.index("cargo:build --bin vllm-router") > next(
            index
            for index, line in enumerate(calls)
            if line.startswith("router:timing:")
        )


@pytest.mark.parametrize(
    "enabled,build_id,expected",
    [(None, None, 0), ("1", "test-build", 0), ("1", None, 1)],
)
def test_agent_hook_creates_host_artifacts_before_docker(
    tmp_path, enabled, build_id, expected
):
    host = tmp_path / "host-artifacts"
    script = (
        (ROOT / ".buildkite/hooks/pre-command")
        .read_text()
        .replace("/tmp/kv-reliability", str(host))
    )
    environment = dict(os.environ)
    for name in ["KV_RELIABILITY_ARTIFACTS", "BUILDKITE_BUILD_ID"]:
        environment.pop(name, None)
    if enabled is not None:
        environment["KV_RELIABILITY_ARTIFACTS"] = enabled
    if build_id is not None:
        environment["BUILDKITE_BUILD_ID"] = build_id
    result = subprocess.run(
        [bash_executable(), "-c", script],
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == expected, result.stderr
    assert Path(f"{host}-test-build").exists() == (
        enabled == "1" and build_id is not None
    )
    if enabled == "1" and build_id is not None:
        assert Path(f"{host}-{build_id}").stat().st_uid == tmp_path.stat().st_uid


@pytest.mark.parametrize(
    "enabled,build_id,expected",
    [
        (None, None, 0),
        ("1", "test-build", 0),
        ("1", None, 1),
        ("1", "../other-build", 1),
    ],
)
def test_post_artifact_removes_only_current_build(
    tmp_path, enabled, build_id, expected
):
    prefix = tmp_path / "kv-reliability"
    current = Path(f"{prefix}-test-build")
    other = Path(f"{prefix}-other-build")
    outside = tmp_path / "outside"
    for directory in [current, other, outside]:
        directory.mkdir()
        (directory / "report.xml").write_text("retained")
    (current / "outside").symlink_to(outside, target_is_directory=True)
    script = (
        (ROOT / ".buildkite/hooks/post-artifact")
        .read_text()
        .replace("/tmp/kv-reliability", str(prefix))
    )
    environment = dict(os.environ)
    for name in ["KV_RELIABILITY_ARTIFACTS", "BUILDKITE_BUILD_ID"]:
        environment.pop(name, None)
    if enabled is not None:
        environment["KV_RELIABILITY_ARTIFACTS"] = enabled
    if build_id is not None:
        environment["BUILDKITE_BUILD_ID"] = build_id
    result = subprocess.run(
        [bash_executable(), "-c", script],
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == expected, result.stderr
    assert current.exists() == (enabled != "1" or build_id != "test-build")
    assert (other / "report.xml").read_text() == "retained"
    assert (outside / "report.xml").read_text() == "retained"


def test_post_artifact_cleanup_failure_keeps_job_result(tmp_path):
    commands = tmp_path / "commands"
    write_command(commands / "rm", "exit 37\n")
    script = (
        (ROOT / ".buildkite/hooks/post-artifact")
        .read_text()
        .replace("/tmp/kv-reliability", str(tmp_path / "kv-reliability"))
    )
    environment = dict(
        os.environ,
        KV_RELIABILITY_ARTIFACTS="1",
        BUILDKITE_BUILD_ID="test-build",
        PATH=str(commands) + os.pathsep + os.environ["PATH"],
    )
    result = subprocess.run(
        [bash_executable(), "-c", script],
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert "Warning: could not remove" in result.stderr


def test_dependency_mode_installs_gdb_and_only_mock_python_requirements(tmp_path):
    bash = bash_executable()
    scripts = tmp_path / ".buildkite/scripts"
    scripts.mkdir(parents=True)
    installer = (ROOT / ".buildkite/scripts/install_packages.sh").read_text()
    (scripts / "install_packages.sh").write_text(
        installer.replace("/tmp/venv", str(tmp_path / "venv"))
    )
    shutil.copyfile(
        ROOT / ".buildkite/ci_apt_packages.conf",
        tmp_path / ".buildkite/ci_apt_packages.conf",
    )
    requirements = tmp_path / ".buildkite/requirements"
    requirements.mkdir()
    shutil.copyfile(
        ROOT / ".buildkite/requirements/kv-reliability.txt",
        requirements / "kv-reliability.txt",
    )
    commands = tmp_path / "commands"
    commands.mkdir()
    write_command(
        commands / "apt-get",
        """
for argument in "$@"; do
  case "$argument" in *$'\\r'*) exit 98 ;; esac
done
printf 'apt-get:%s\\n' "$*" >> "$ACC_TRACE"
""",
    )
    write_command(
        commands / "python3",
        """
printf 'python3:%s\n' "$*" >> "$ACC_TRACE"
if [ "$1 $2" = '-m venv' ]; then
  mkdir -p "$3/bin"
  printf 'export PATH=%q:$PATH\n' "$3/bin" > "$3/bin/activate"
fi
""",
    )
    for unwanted in ("buildkite-agent", "pip", "cargo"):
        write_command(commands / unwanted, "exit 99\n")
    trace = tmp_path / "commands.log"
    environment = dict(os.environ)
    environment.update(
        PATH=str(commands) + os.pathsep + environment["PATH"], ACC_TRACE=str(trace)
    )
    result = subprocess.run(
        [bash, "-c", "source .buildkite/scripts/install_packages.sh python-acc"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    calls = trace.read_text().splitlines()
    apt_install = next(line for line in calls if line.startswith("apt-get:install"))
    assert {"gdb", "python3-venv"}.issubset(apt_install.split())
    assert any(line.endswith("requirements/kv-reliability.txt") for line in calls)


def test_generic_debug_function_uses_its_definition_for_every_instance():
    pause = RequestPause.__new__(RequestPause)
    pause.breakpoint = None
    pause.paused_call = None
    pause.stops = queue.Queue()
    pause._resume_other_threads = Mock()
    pause._park_request = Mock()
    pause.command = Mock(
        side_effect=[
            '1^error,msg="Function not defined"',
            '2^done,symbols={debug=[{filename="src/policy.rs",symbols=['
            '{line="230",name="policy::pin_credit<IteratorA>"},'
            '{line="230",name="policy::pin_credit<IteratorB>"}]}]}',
            '3^done,bkpt={number="4",addr="<MULTIPLE>"}',
            "4^done",
            "5^done",
            "6^done",
        ]
    )
    pause.arm("policy::pin_credit", ignore=2)
    commands = [call.args[0] for call in pause.command.call_args_list]
    assert commands[1] == '-symbol-info-functions --name "^policy::pin_credit[<]"'
    assert commands[2] == '-break-insert "src/policy.rs:230"'
    assert commands[3] == "-break-after 4 2"
    pause.stops.put('*stopped,reason="breakpoint-hit",bkptno="4.2",thread-id="7"')
    pause.wait()
    pause._resume_other_threads.assert_called_once_with("7")
    pause._park_request.assert_called_once_with("7")
    pause.resume()
    assert pause.breakpoint is None
    assert [call.args[0] for call in pause.command.call_args_list][-2:] == [
        "-break-delete 4",
        "-exec-continue --all",
    ]


@pytest.mark.parametrize(
    "symbols",
    [
        "2^done,symbols={}",
        '2^done,symbols={debug=[{filename="one.rs",symbols=[{line="1"}]},'
        '{filename="two.rs",symbols=[{line="2"}]}]}',
    ],
    ids=["missing", "ambiguous"],
)
def test_generic_debug_function_without_a_unique_definition_fails(symbols):
    pause = RequestPause.__new__(RequestPause)
    pause.breakpoint = None
    pause.command = Mock(side_effect=['1^error,msg="Function not defined"', symbols])
    with pytest.raises(AssertionError, match="retain an unambiguous definition"):
        pause.arm("policy::pin_credit")
    assert pause.breakpoint is None
    assert pause.command.call_count == 2
