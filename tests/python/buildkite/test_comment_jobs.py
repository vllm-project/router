"""Native PR-comment selection reuses the existing Buildkite test jobs."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / ".buildkite/scripts"))
import skip_docs  # noqa: E402
import upload_pipeline  # noqa: E402

pytestmark = [pytest.mark.ready, pytest.mark.cpu]
BOOTSTRAP = ROOT / ".buildkite/bootstrap-upload-steps.yml"


@pytest.fixture
def comment_run(monkeypatch):
    monkeypatch.setenv("BUILDKITE_GITHUB_EVENT", "issue_comment")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "123")
    monkeypatch.delenv("BUILDKITE_PULL_REQUEST_LABELS", raising=False)
    monkeypatch.delenv("ROCM_ONLY", raising=False)
    monkeypatch.setattr(
        skip_docs,
        "docs_only_change",
        lambda env: pytest.fail("an explicit comment must bypass docs-only detection"),
    )
    monkeypatch.setattr(
        upload_pipeline,
        "resolve_changed_files",
        lambda env: pytest.fail("an explicit comment must bypass path filtering"),
    )
    uploads = []

    def upload(command, *, input, text, check):
        assert command == ["buildkite-agent", "pipeline", "upload"]
        assert text and check
        uploads.append(yaml.safe_load(input))

    monkeypatch.setattr(upload_pipeline.subprocess, "run", upload)

    def run(body, *, action="created", bootstrap=False):
        uploads.clear()

        def webhook(command, **kwargs):
            assert command == [
                "buildkite-agent",
                "meta-data",
                "get",
                "buildkite:webhook",
            ]
            return json.dumps({"action": action, "comment": {"body": body}})

        monkeypatch.setattr(upload_pipeline.subprocess, "check_output", webhook)
        if bootstrap:
            with pytest.raises(SystemExit) as result:
                skip_docs.main()
            return result.value.code, uploads
        result = upload_pipeline.main(
            ["--upload", "--filter-pr-changes", str(BOOTSTRAP)]
        )
        return result, uploads

    return run


@pytest.mark.parametrize(
    "selector,expected,image",
    [
        ("pd-disagg-smoke", "pd-disagg-smoke", True),
        ("ready/grpc-pd-disagg-smoke", "grpc-pd-disagg-smoke", True),
        ("kv-aware-hybrid-smoke", "kv-aware-hybrid-smoke", True),
        ("nightly/pd-disagg-test", "pd-disagg-test", True),
        ("grpc-pd-disagg-test", "grpc-pd-disagg-test", True),
        ("grpc-perf-e2e", "grpc-perf-e2e", True),
        ("router-policy-perf-e2e", "router-policy-perf-e2e", True),
        ("router-policy-pd-disagg-perf-e2e", "router-policy-pd-disagg-perf-e2e", True),
        ("l1-encode-perf-e2e", "l1-encode-perf-e2e", True),
        ("pd-disagg-moriio-smoke-job", "pd-disagg-moriio-smoke-job", False),
        ("pd-disagg-moriio-rdma-smoke", "pd-disagg-moriio-rdma-smoke", False),
        ("ready/:rust: Rust Unit Tests", ":rust: Rust Unit Tests", False),
        ("ready/:rust: Rust Integration Tests", ":rust: Rust Integration Tests", False),
        ("ready/:python: Python Tests", ":python: Python Tests", False),
        ("nightly/:rust: Rust Unit Tests", ":rust: Rust Unit Tests", False),
        (
            "nightly/:rust: Rust Integration Tests",
            ":rust: Rust Integration Tests",
            False,
        ),
        ("nightly/:python: Python Tests", ":python: Python Tests", False),
    ],
)
def test_native_comment_selects_one_existing_test_and_prerequisites(
    selector, expected, image, comment_run
):
    result, uploads = comment_run(f"/ci {selector}", bootstrap=True)
    assert result == 0
    (pipeline,) = uploads
    *prerequisites, job = pipeline["steps"]
    assert expected in (job.get("key"), job.get("label"))
    assert [step["key"] for step in prerequisites] == (
        ["build", "image-build"] if image else ["build"]
    )
    assert "RUST_IMAGE" in pipeline["env"]
    assert set(job["depends_on"]) == ({"build", "image-build"} if image else {"build"})
    assert "source_file_dependencies" not in job
    assert "mirror_hardwares" not in job
    assert "pull_request.labels" not in job.get("if", "")
    if image:
        assert prerequisites[-1]["if"] == 'build.env("ROCM_ONLY") != "1"'
        assert "ROCM_ONLY" in job["if"]


def test_exact_label_selects_the_two_gpu_smoke(comment_run):
    result, uploads = comment_run(
        "/ci :satellite: gRPC P/D Disaggregation Smoke (2 GPUs)"
    )
    assert result == 0
    job = uploads[0]["steps"][-1]
    assert job["key"] == "grpc-pd-disagg-smoke"
    container = job["plugins"][0]["kubernetes"]["podSpec"]["containers"][0]
    assert container["resources"]["requests"]["nvidia.com/gpu"] == 2
    assert "ready and L4 and cards_2" in str(job["command"])


@pytest.mark.parametrize(
    "body",
    [
        "/ci",
        "/ci list",
        "/ci unknown-job",
        "/ci :rust: Rust Unit Tests",
        "/ci pd-disagg-moriio-test",
        "/ci pd-disagg-moriio-rdma-test",
        "/ci pd-disagg-smoke\n/ci grpc-pd-disagg-smoke",
        "please /ci pd-disagg-smoke",
        "/ci-cuda pd-disagg-smoke",
    ],
)
def test_invalid_or_nonindependent_requests_do_not_upload_anything(
    body, comment_run, capsys
):
    result, uploads = comment_run(body, bootstrap=True)
    assert result == 1
    assert not uploads
    assert "Comment CI:" in capsys.readouterr().err


@pytest.mark.parametrize("action", ["edited", "deleted"])
def test_only_new_comments_can_upload(action, comment_run):
    result, uploads = comment_run("/ci pd-disagg-smoke", action=action)
    assert result == 1
    assert not uploads


def test_non_pr_comment_fails_before_reading_webhook(comment_run, monkeypatch):
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "false")
    result, uploads = comment_run("/ci pd-disagg-smoke")
    assert result == 1
    assert not uploads


def test_nvidia_request_preserves_rocm_only_exclusion(comment_run, monkeypatch):
    monkeypatch.setenv("ROCM_ONLY", "1")
    result, uploads = comment_run("/ci pd-disagg-smoke")
    assert result == 1
    assert not uploads


def test_metadata_failure_cannot_fall_back_to_the_full_pipeline(monkeypatch, capsys):
    monkeypatch.setenv("BUILDKITE_GITHUB_EVENT", "issue_comment")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "123")

    def unavailable(command, **kwargs):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(upload_pipeline.subprocess, "check_output", unavailable)
    monkeypatch.setattr(
        upload_pipeline.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("metadata failure cannot upload anything"),
    )
    assert upload_pipeline.main(["--upload", str(BOOTSTRAP)]) == 1
    assert "Comment CI:" in capsys.readouterr().err


@pytest.mark.parametrize("event", ["pull_request", "push", "schedule"])
def test_regular_events_still_upload_the_original_bootstrap(event, monkeypatch):
    monkeypatch.setenv("BUILDKITE_GITHUB_EVENT", event)
    monkeypatch.setattr(skip_docs, "docs_only_change", lambda env: False)
    calls = []
    monkeypatch.setattr(
        skip_docs.subprocess, "run", lambda *args, **kwargs: calls.append(args[0])
    )
    skip_docs.main()
    assert calls == [["buildkite-agent", "pipeline", "upload", str(BOOTSTRAP)]]


@pytest.mark.parametrize(
    "extra,error",
    [
        ({"depends_on": "another-test"}, "other test steps"),
        ({"if": 'build.source == "schedule"'}, "condition"),
        ({"if": False}, "condition"),
        ({"skip": True}, "skipped"),
        ({"parallelism": 2}, "multiple jobs"),
    ],
)
def test_selection_rejects_unsupported_target(
    tmp_path, extra, error
):
    step = {"key": "example", "command": "true", **extra}
    for tier in ("ready", "merge", "nightly"):
        (tmp_path / f"test-{tier}.yml").write_text(
            yaml.safe_dump({"steps": [step] if tier == "ready" else []}),
            encoding="utf-8",
        )
    with pytest.raises(ValueError, match=error):
        upload_pipeline.render_comment_job(
            "example", tmp_path / "bootstrap-upload-steps.yml"
        )
