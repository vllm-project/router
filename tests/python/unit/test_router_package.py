"""Keep the router package independent of a worker's vLLM installation."""

import ast
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from packaging.requirements import Requirement

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

pytestmark = [pytest.mark.ready, pytest.mark.cpu]
ROOT = Path(__file__).resolve().parents[3]


def test_router_has_no_vllm_dependency_or_worker_plugins():
    with (ROOT / "pyproject.toml").open("rb") as file:
        project = tomllib.load(file)["project"]
    dependencies = {Requirement(dep).name.lower() for dep in project["dependencies"]}
    assert "vllm" not in dependencies
    for group in project.get("entry-points", {}):
        assert not group.startswith("vllm."), group


def test_router_does_not_import_vllm():
    # Include deferred imports that a CLI smoke test would never exercise.
    for path in (ROOT / "py_src" / "vllm_router").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                modules = [node.module]
            else:
                continue
            for module in modules:
                assert module.split(".")[0] != "vllm", f"{path}:{node.lineno}"


@pytest.mark.skipif(not shutil.which("bash"), reason="requires bash")
def test_backend_script_finds_binary_without_importing_worker(tmp_path):
    package = tmp_path / "vllm"
    package.mkdir()
    (package / "__init__.py").write_text("raise AssertionError('imported vllm')")
    binary = package / "vllm-rs"
    binary.touch(mode=0o755)
    (tmp_path / "python").symlink_to(sys.executable)
    path = subprocess.check_output(
        [
            shutil.which("bash"),
            "-c",
            'source "$1"; vllm_rs_bin',
            "bash",
            ROOT / "scripts/backend/common.sh",
        ],
        env={
            **os.environ,
            "VLLM_RS": "",
            "PATH": str(tmp_path),
            "PYTHONPATH": str(tmp_path),
        },
        cwd=tmp_path,
        text=True,
    )
    assert Path(path.strip()) == binary
