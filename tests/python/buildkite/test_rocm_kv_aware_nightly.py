"""Early setup failures must not publish evidence from a previous attempt."""

import os
from pathlib import Path
import shutil
import shlex
import subprocess
import sys

import pytest
import yaml

pytestmark = [pytest.mark.ready, pytest.mark.cpu]
ROOT = Path(__file__).resolve().parents[3]


def _step(platform):
    lane = "test-nightly.yml" if platform == "rocm" else "test-ready.yml"
    key = "rocm-kv-aware-smoke" if platform == "rocm" else "kv-aware-hybrid-smoke"
    pipeline = yaml.safe_load((ROOT / ".buildkite" / lane).read_text(encoding="utf-8"))
    return next(
        step
        for group in pipeline["steps"]
        if isinstance(group, dict)
        for step in group.get("steps", [group])
        if step.get("key") == key
    )


def test_setup_failure_removes_stale_worker_logs(tmp_path):
    bash = os.environ.get("TEST_BASH") or shutil.which("bash")
    if not bash:
        pytest.skip("bash is required to execute the pipeline command")
    step = _step("rocm")
    assert 'build.source == "schedule"' in step["if"]
    # Relocate only the artifact root. Fail at the first external setup command.
    command = (
        step["command"]
        .replace("/workdir/target/ci-logs/kv-aware-rocm", tmp_path.as_posix())
        .replace("$$", "$")
    )
    stale = tmp_path / "kv_aware_worker_logs_old" / "worker.log"
    stale.parent.mkdir()
    stale.write_text("previous success", encoding="utf-8")
    fault = "timeout() { echo setup-started; return 42; }; export -f timeout\n"
    result = subprocess.run(
        [bash, "-c", fault + command],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 42, result.stderr
    assert result.stdout.strip() == "setup-started"
    assert not stale.exists()


@pytest.mark.parametrize("platform", ["cuda", "rocm"])
@pytest.mark.parametrize("available,count", [(True, 0), (True, 1), (False, 1)])
def test_gpu_preflight_prevents_skipped_success(tmp_path, platform, available, count):
    bash = os.environ.get("TEST_BASH") or shutil.which("bash")
    if not bash:
        pytest.skip("bash is required to execute the pipeline command")
    step = _step(platform)
    # Keep the real CLI, session hook and hardware marks; replace model work only.
    probe = tmp_path / "test_probe.py"
    probe.write_text(
        "import pytest\nfrom tests.python.helpers.mark import hardware_marks\n"
        "pytestmark = [pytest.mark.ready, *hardware_marks(res={'cuda': 'H100', 'rocm': 'MI300'}, num_cards=1)]\n"
        "def test_probe(): pass\n",
        encoding="utf-8",
    )
    (tmp_path / "torch.py").write_text(
        "from types import SimpleNamespace\n"
        f"version = SimpleNamespace(hip={'test-rocm' if platform == 'rocm' else None!r})\n"
        f"cuda = SimpleNamespace(is_available=lambda: {available}, device_count=lambda: {count})\n",
        encoding="utf-8",
    )
    target = "tests/python/e2e/function/kv_aware/test_kv_aware_hybrid_prefix_cache.py"
    if platform == "rocm":
        target += "::test_kv_aware_hybrid_prefix_reuse[qwen3_0_6b_rocm-grpc]"
    assert target in step["command"]
    command = (
        step["command"]
        .replace("/tmp/kv-aware-hybrid", (tmp_path / "evidence").as_posix())
        .replace(
            "/workdir/target/ci-logs/kv-aware-rocm", (tmp_path / "evidence").as_posix()
        )
        .replace(
            target,
            shlex.quote(probe.as_posix()),
        )
        .replace(
            "--confcutdir=tests/python/e2e/function/kv_aware",
            f"--confcutdir={shlex.quote(tmp_path.as_posix())} -p tests.python.e2e.function.kv_aware.conftest",
        )
        .replace("$$", "$")
    )
    shim = f'python3() {{ {shlex.quote(Path(sys.executable).as_posix())} "$@"; }}\n'
    shim += """python() {
      if [[ "$1" == "-c" ]]; then return 0; fi
      python3 "$@"
    }
    timeout() {
      case "$2" in
        600) return 0 ;;
        1800) shift 2; "$@" ;;
        *) return 99 ;;
      esac
    }
    export -f python3 python timeout
    """
    result = subprocess.run(
        [bash, "-c", shim + command],
        cwd=ROOT,
        env=dict(
            os.environ,
            PYTHONPATH=os.pathsep.join((str(tmp_path), str(ROOT))),
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        ),
        capture_output=True,
        text=True,
        timeout=20,
    )
    if available and count >= 1:
        assert result.returncode == 0, result.stdout + result.stderr
        assert "1 passed" in result.stdout
    else:
        assert result.returncode != 0, result.stdout
        assert f"requires an available {platform} GPU" in result.stderr
