"""The mock reliability job must include debug cases and retain failed reports."""

import os
from pathlib import Path
import queue
import shutil
import subprocess
import tarfile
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


@pytest.mark.parametrize(
    "pipeline,key",
    [
        ("test-ready.yml", "kv-reliability-ready"),
        ("test-nightly.yml", "kv-reliability-nightly"),
    ],
)
@pytest.mark.parametrize("failed_stage", [None, "dependencies", "build", "pytest"])
def test_job_propagates_failures_and_removes_old_evidence(
    tmp_path, pipeline, key, failed_stage
):
    bash = bash_executable()
    config = yaml.safe_load(
        (ROOT / ".buildkite" / pipeline).read_text(encoding="utf-8")
    )
    job = next(
        step
        for group in config["steps"]
        for step in group.get("steps", [])
        if step.get("key") == key
    )
    docker = job["plugins"][0]["docker#v5.11.0"]
    assert "SYS_PTRACE" in docker["add-caps"]
    assert docker["command"][:2] == ["bash", "-c"]
    script = docker["command"][2]
    assert any(line.lstrip().startswith("pytest ") for line in script.splitlines()), (
        "The job must invoke pytest directly in its YAML command"
    )
    assert job["artifact_paths"] == [
        "target/ci-logs/kv-reliability/junit.xml",
        "target/ci-logs/kv-reliability-diagnostics.tar.gz",
    ]
    scripts = tmp_path / ".buildkite/scripts"
    scripts.mkdir(parents=True)
    shutil.copyfile(
        ROOT / ".buildkite/scripts/setup_kv_reliability.sh",
        scripts / "setup_kv_reliability.sh",
    )
    (scripts / "install_packages.sh").write_text(
        'printf "dependencies:%s\\n" "$1" >> "$ACC_TRACE"\n'
        'if [ "$ACC_FAILURE_STAGE" = dependencies ]; then return 31; fi\n'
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
mkdir -p target/ci-logs/kv-reliability/cases
printf '<testsuite/>' > target/ci-logs/kv-reliability/junit.xml
printf 'current run' > target/ci-logs/kv-reliability/cases/router.log
chmod 600 target/ci-logs/kv-reliability/cases/router.log
ln -s /workdir/unavailable target/ci-logs/kv-reliability/cases/current
if [ "$ACC_FAILURE_STAGE" = pytest ]; then exit 33; fi
""",
    )
    evidence = tmp_path / "target/ci-logs/kv-reliability"
    evidence.mkdir(parents=True)
    stale = evidence / "old-success.log"
    stale.write_text("previous run")
    bundle = tmp_path / "target/ci-logs/kv-reliability-diagnostics.tar.gz"
    bundle.write_text("old archive")
    trace = tmp_path / "commands.log"
    environment = dict(os.environ)
    environment.update(
        PATH=str(commands) + os.pathsep + environment["PATH"],
        ACC_TRACE=str(trace),
        ACC_FAILURE_STAGE=failed_stage or "none",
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
        == {None: 0, "dependencies": 31, "build": 32, "pytest": 33}[failed_stage]
    ), result.stderr
    assert not stale.exists()
    with tarfile.open(bundle) as archive:
        members = archive.getmembers()
        assert all(member.isfile() for member in members)
        contents = {
            member.name.removeprefix("./"): archive.extractfile(member).read()
            for member in members
        }
    assert "old-success.log" not in contents
    calls = trace.read_text().splitlines()
    assert calls[0] == "dependencies:python-acc"
    assert [line for line in calls if line.startswith("cargo:")] == (
        [] if failed_stage == "dependencies" else ["cargo:build --bin vllm-router"]
    )
    pytest_calls = [line for line in calls if line.startswith("pytest:")]
    if failed_stage in ("dependencies", "build"):
        assert not pytest_calls
        assert not (evidence / "junit.xml").exists()
        assert not contents
    else:
        assert len(pytest_calls) == 1
        arguments = pytest_calls[0].split()
        assert "tests/python/e2e/acc" in arguments
        assert not {"-m", "-k"}.intersection(arguments), (
            "CI must include every GDB case"
        )
        assert (evidence / "junit.xml").is_file()
        assert (evidence / "cases/router.log").stat().st_mode & 0o044 == 0o044
        assert contents["cases/router.log"] == b"current run"
        assert contents["junit.xml"] == b"<testsuite/>"
        assert bundle.stat().st_mode & 0o044 == 0o044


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
