"""Run the premerge entrypoints without Docker or registry credentials."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest
import yaml

pytestmark = [pytest.mark.ready, pytest.mark.cpu]
ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def build(tmp_path):
    pipeline = yaml.safe_load(
        (ROOT / ".buildkite/bootstrap-upload-steps.yml").read_text(encoding="utf-8")
    )
    commands = {
        step["command"].split()[-1]: step["command"]
        for step in pipeline["steps"][0]["steps"]
        if "command" in step
    }
    for path in (
        "Cargo.toml",
        "Cargo.lock",
        ".cargo/config.toml",
        "docker/Dockerfile.ci-rust",
        ".buildkite/ci_apt_packages.conf",
        ".buildkite/scripts/install_packages.sh",
        ".buildkite/scripts/build-premerge.sh",
    ):
        dest = tmp_path / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, dest)
    tools = tmp_path / "bin"
    tools.mkdir()
    for name, body in {
        "aws": "echo test-password",
        "buildkite-agent": """
echo "$1" >> calls
echo "$@" > annotation
[[ ! -f reject-annotation ]]
""",
        "docker": """
echo "$1" >> calls
case "$1" in
  buildx)
    [[ $2 == imagetools && $3 == inspect && $4 == --raw ]] || exit 99
    case "$PROBE" in
      hit) exit 0 ;;
      missing) echo "ERROR: $5: not found" >&2 ;;
      timeout) exit 124 ;;
      *) echo "$PROBE" >&2 ;;
    esac
    exit 1 ;;
  pull|build|push) [[ "$1" != "$FAIL" ]] ;;
  login) grep -q test-password && [[ "$FAIL" != login ]] || exit 1 ;;
  run)
    while [[ $2 != bash ]]; do shift; done
    echo "$1" > image
    [[ "$FAIL" != run ]] || exit 42 ;;
  *) exit 99 ;;
esac
""",
    }.items():
        stub = tools / name
        stub.write_text("#!/usr/bin/env bash\nset -eu\n" + body)
        stub.chmod(0o755)

    def run(
        job, *, pr="123", branch="main", probe="hit", fail="", rust_image=None, status=0
    ):
        (tmp_path / "calls").write_text("")
        result = subprocess.run(
            commands[job].split(),
            cwd=tmp_path,
            env={
                **os.environ,
                "PATH": str(tools) + os.pathsep + os.environ["PATH"],
                "RUST_IMAGE": rust_image or pipeline["env"]["RUST_IMAGE"],
                "BUILDKITE_PULL_REQUEST": pr,
                "BUILDKITE_BRANCH": branch,
                "BUILDKITE_PIPELINE_DEFAULT_BRANCH": "main",
                "PROBE": probe,
                "FAIL": fail,
            },
        )
        assert result.returncode == status
        return (
            (tmp_path / "calls").read_text().splitlines(),
            (tmp_path / "image").read_text().strip(),
        )

    return run


def test_pr_jobs_share_only_matching_dependencies(build, tmp_path):
    calls, cache = build("rust")
    assert calls == ["pull", "run"]
    assert ":router-rust-deps-" in cache
    (tmp_path / "src").mkdir()
    (tmp_path / "src/lib.rs").write_text("// changed source")
    assert build("wheel") == (calls, cache)
    assert build("rust", rust_image="rust:next")[1] != cache


@pytest.mark.parametrize("path", ["Cargo.lock", ".cargo/config.toml"])
def test_dependency_inputs_invalidate_both_jobs(build, tmp_path, path):
    _, original = build("rust")
    (tmp_path / path).write_text("# changed input")
    _, updated = build("rust")
    assert updated != original
    assert build("wheel")[1] == updated


@pytest.mark.parametrize("job", ["rust", "wheel"])
def test_pr_cache_miss_and_build_failure(build, job):
    calls, image = build(job, fail="pull")
    assert calls == ["pull", "run"]
    assert image.startswith("rust:")
    assert build(job, fail="run", status=42)[0] == ["pull", "run"]


@pytest.mark.parametrize("job", ["rust", "wheel"])
def test_default_branch_restores_existing_image(build, job):
    _, cache = build(job)
    calls = ["buildx", "pull", "run"] if job == "rust" else ["pull", "run"]
    assert build(job, pr="false") == (calls, cache)
    # A failed pull must not trigger another seed, even on the default branch.
    actual, image = build(job, pr="false", fail="pull")
    assert actual == calls
    assert image.startswith("rust:")


def test_only_default_branch_rust_seeds_missing_image(build):
    assert build("rust", pr="false", branch="feature")[0] == ["run"]
    assert build("wheel", pr="false", fail="pull")[0] == ["pull", "run"]
    calls, image = build("rust", pr="false", probe="missing")
    assert calls == ["buildx", "build", "login", "push", "run"]
    assert image == build("rust")[1]


@pytest.mark.parametrize(
    "probe",
    [
        "timeout",
        "ERROR: TLS handshake timeout",
        "ERROR: 401 Unauthorized",
        "ERROR: 403 Forbidden",
        "ERROR: 429 Too Many Requests",
        "ERROR: 503 Service Unavailable",
        "ERROR: unrelated-image: not found",
    ],
)
def test_lookup_errors_skip_cache_creation(build, capfd, probe):
    calls, image = build("rust", pr="false", probe=probe)
    assert calls == ["buildx", "run"]
    assert image.startswith("rust:")
    warning = capfd.readouterr().err
    assert "skipping cache creation" in warning
    assert ("timed out" if probe == "timeout" else probe) in warning


@pytest.mark.parametrize("failure", ["build", "login", "push"])
def test_seed_failures_warn_without_blocking_rust(build, tmp_path, failure):
    _, cache = build("rust")
    calls, image = build("rust", pr="false", probe="missing", fail=failure)
    assert calls[-3:] == [failure, "annotate", "run"]
    annotation = (tmp_path / "annotation").read_text()
    assert "--style warning" in annotation
    assert cache in annotation
    if failure == "build":
        assert "build failed" in annotation
        assert image.startswith("rust:")
    else:
        assert "publication failed" in annotation
        assert image == cache


def test_annotation_failure_does_not_block_build(build, tmp_path, capfd):
    (tmp_path / "reject-annotation").touch()
    calls, _ = build("rust", pr="false", probe="missing", fail="push")
    assert calls[-2:] == ["annotate", "run"]
    assert "Could not annotate" in capfd.readouterr().err
