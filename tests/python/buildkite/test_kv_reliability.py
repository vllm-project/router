"""CPU Python jobs must retain diagnostics and include all mock debug cases."""

import os
from pathlib import Path
import queue
import shutil
import subprocess
from unittest.mock import Mock

import pytest
import yaml

from tests.python.e2e.acc.request_pause import RequestPause


pytestmark = [pytest.mark.ready, pytest.mark.cpu]
ROOT = Path(__file__).resolve().parents[3]


def write_command(path, body):
    path.write_text("#!/usr/bin/env bash\nset -eu\n" + body)
    path.chmod(0o755)


def bash_executable():
    bash = os.environ.get("TEST_BASH") or shutil.which("bash")
    if not bash:
        pytest.skip("bash is required to execute the CI job")
    return bash


@pytest.mark.parametrize("pipeline", ["test-ready.yml", "test-nightly.yml"])
@pytest.mark.parametrize(
    "failed_stage",
    [None, "python_dependencies", "unit_tests", "dependencies", "build", "pytest"],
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
    ), "Mock reliability must run inside the existing Python job"
    docker = job["plugins"][0]["docker#v5.11.0"]
    assert docker["mount-buildkite-agent"] is True
    assert "SYS_PTRACE" in docker["add-caps"]
    assert (
        "/tmp/kv-reliability/$BUILDKITE_BUILD_ID:/tmp/kv-reliability"
        in docker["volumes"]
    )
    assert docker["command"][:2] == ["bash", "-c"]
    script = docker["command"][2]
    assert any(line.lstrip().startswith("pytest ") for line in script.splitlines()), (
        "The job must invoke pytest directly in its YAML command"
    )
    coverage = pipeline == "test-nightly.yml"
    assert job["artifact_paths"] == (
        (["coverage.xml"] if coverage else [])
        + ["/tmp/kv-reliability/$BUILDKITE_BUILD_ID/**/*"]
    )
    assert "--basetemp=/tmp/kv-reliability/cases" in script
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
    write_command(
        commands / "cargo",
        """
printf 'cargo:%s\n' "$*" >> "$ACC_TRACE"
if [ "$ACC_FAILURE_STAGE" = build ]; then exit 32; fi
""",
    )
    write_command(commands / "install", 'printf "install:%s\\n" "$*" >> "$ACC_TRACE"\n')
    write_command(
        commands / "pytest",
        """
printf 'pytest:%s\n' "$*" >> "$ACC_TRACE"
if [[ "$*" == *--ignore=tests/python/e2e* ]]; then
  if [[ "$*" == *--cov=vllm_router* ]]; then
    printf '<coverage />' > coverage.xml
  fi
  if [ "$ACC_FAILURE_STAGE" = unit_tests ]; then exit 34; fi
  exit 0
fi
mkdir -p "$ACC_ARTIFACT_DIR/cases"
printf 'current run' > "$ACC_ARTIFACT_DIR/cases/router.log"
chmod 600 "$ACC_ARTIFACT_DIR/cases/router.log"
ln -s /workdir/unavailable "$ACC_ARTIFACT_DIR/cases/current"
ln -s "$ACC_EXTERNAL_DIR" "$ACC_ARTIFACT_DIR/cases/external"
if [ "$ACC_FAILURE_STAGE" = pytest ]; then exit 33; fi
""",
    )
    evidence.mkdir(parents=True)
    stale = evidence / "old-success.log"
    stale.write_text("previous run")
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
    command = [bash, *docker["command"][1:]]
    result = subprocess.run(
        command,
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
            "build": 32,
            "pytest": 33,
        }[failed_stage]
    ), result.stderr
    assert evidence.is_dir() and not stale.exists()
    paths = list(evidence.rglob("*"))
    assert not any(path.is_symlink() for path in paths)
    contents = {
        path.relative_to(evidence).as_posix(): path.read_bytes()
        for path in paths
        if path.is_file()
    }
    assert outside_log.read_text() == "outside the diagnostic directory"
    assert outside_log.stat().st_mode & 0o077 == 0
    assert not list(evidence.rglob("*.tar.gz"))
    assert "old-success.log" not in contents
    calls = trace.read_text().splitlines()
    assert calls[0] == "dependencies:python"
    unit_calls = [
        line for line in calls if line.startswith("pytest:") and "--ignore=" in line
    ]
    if failed_stage == "python_dependencies":
        assert not unit_calls
    else:
        assert len(unit_calls) == 1
        expected = "pytest:tests/python/ -v --ignore=tests/python/e2e -m ready and cpu"
        if coverage:
            expected += " --cov=vllm_router --cov-report=xml --cov-report=term"
        assert unit_calls[0] == expected
    assert (tmp_path / "coverage.xml").exists() == (
        coverage and failed_stage != "python_dependencies"
    )
    if failed_stage not in ("python_dependencies", "unit_tests"):
        assert calls.index(unit_calls[0]) < calls.index("dependencies:python-acc")
    assert [line for line in calls if line.startswith("cargo:")] == (
        []
        if failed_stage in ("python_dependencies", "unit_tests", "dependencies")
        else ["cargo:build --bin vllm-router"]
    )
    pytest_calls = [
        line for line in calls if line.startswith("pytest:") and "--ignore=" not in line
    ]
    if failed_stage in ("python_dependencies", "unit_tests", "dependencies", "build"):
        assert not pytest_calls
        assert not contents
    else:
        assert len(pytest_calls) == 1
        assert calls.index(unit_calls[0]) < calls.index(pytest_calls[0])
        arguments = pytest_calls[0].split()
        assert "tests/python/e2e/acc" in arguments
        assert not {"-m", "-k"}.intersection(arguments), (
            "CI must include every GDB case"
        )
        assert arguments[arguments.index("-n") + 1] == "4"
        assert not any(argument.startswith("--junitxml") for argument in arguments)
        assert (evidence / "cases/router.log").stat().st_mode & 0o044 == 0o044
        assert contents["cases/router.log"] == b"current run"
        assert set(contents) == {"cases/router.log"}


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
