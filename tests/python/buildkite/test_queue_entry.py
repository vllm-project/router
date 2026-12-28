"""Exercise the actual Buildkite bootstrap with GitHub queue snapshots."""

import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / ".buildkite/scripts"))
import queue_entry  # noqa: E402
import skip_docs  # noqa: E402

pytestmark = [pytest.mark.ready, pytest.mark.cpu]

QUEUE = {
    "BUILDKITE_BRANCH": "gh-readonly-queue/main/pr-42-abcdef",
    "BUILDKITE_MERGE_QUEUE_BASE_BRANCH": "main",
    "BUILDKITE_PIPELINE_DEFAULT_BRANCH": "main",
    "BUILDKITE_PULL_REQUEST": "false",
    "BUILDKITE_COMMIT": "a" * 40,
}


@pytest.fixture
def repo(monkeypatch):
    repo = {
        "ref": {"target": {"oid": QUEUE["BUILDKITE_COMMIT"]}},
        "pullRequest": {
            "headRefOid": "b" * 40,
            "baseRefName": "main",
            "state": "OPEN",
            "mergeQueueEntry": {"id": "entry", "enqueuedAt": "2026-12-25T12:00:00Z"},
            "labels": {
                "nodes": [{"name": "ready"}],
                "pageInfo": {"hasNextPage": False},
            },
            "timelineItems": {"nodes": [], "pageInfo": {"hasPreviousPage": False}},
        },
    }

    def lookup(number, branch):
        assert number == 42 and branch == QUEUE["BUILDKITE_BRANCH"]
        return repo

    def git(*args):
        if args == ("rev-parse", "HEAD"):
            return QUEUE["BUILDKITE_COMMIT"]
        assert args == ("merge-base", "--is-ancestor", "b" * 40, "HEAD")

    monkeypatch.setattr(queue_entry, "lookup", lookup)
    monkeypatch.setattr(queue_entry, "git", git)
    monkeypatch.setattr(skip_docs, "docs_only_change", lambda env: False)
    return repo


def keys(plan):
    return {
        step["key"]
        for step in plan["steps"]
        if isinstance(step, dict) and "key" in step
    }


@pytest.mark.parametrize(
    "labels", [[], ["ready"], ["nightly-test"], ["ready", "nightly-test"]]
)
def test_label_selection(repo, labels):
    repo["pullRequest"]["labels"]["nodes"] = [{"name": name} for name in labels]
    if not labels:
        with pytest.raises(SystemExit, match="test labels"):
            skip_docs.plan(QUEUE)
        return
    plan = skip_docs.plan(QUEUE)
    expected = {"build", "image-build"}
    if "ready" in labels:
        expected.add("upload-ready-pipeline")
    if "nightly-test" in labels:
        expected.add("upload-nightly-pipeline")
    assert keys(plan) == expected
    jobs = plan["steps"][0]["steps"]
    variant = "full" if "nightly-test" in labels else "fast"
    assert [job["key"] for job in jobs] == [
        "queue-rust-tests",
        f"build-rust-{variant}",
        f"build-wheel-{variant}",
    ]
    assert ("full optimization" in jobs[1]["label"]) == ("nightly-test" in labels)
    assert "variant:" not in yaml.safe_dump(plan)
    assert plan["steps"][-2] == "wait"
    assert (
        plan["steps"][-1]["env"]["ROUTER_QUEUE_SNAPSHOT"]
        == queue_entry.admission(QUEUE)[0]
    )


@pytest.mark.parametrize(
    "failure", ["checkout", "ref", "entry", "branch", "metadata", "label", "history"]
)
def test_reject_unverified_group(repo, failure):
    env = QUEUE.copy()
    pr = repo["pullRequest"]
    if failure == "checkout":
        env["BUILDKITE_COMMIT"] = "c" * 40
    elif failure == "ref":
        repo["ref"] = None
    elif failure == "entry":
        pr["mergeQueueEntry"] = None
    elif failure == "branch":
        env["BUILDKITE_BRANCH"] = "feature"
    elif failure == "metadata":
        del env["BUILDKITE_MERGE_QUEUE_BASE_BRANCH"]
    elif failure == "label":
        pr["timelineItems"]["nodes"].append(
            {"createdAt": "2026-12-25T12:01:00Z", "label": {"name": "nightly-test"}}
        )
    else:
        pr["labels"]["pageInfo"]["hasNextPage"] = True
    with pytest.raises(SystemExit):
        skip_docs.plan(env)


PR = {
    "BUILDKITE_PULL_REQUEST": "42",
    "BUILDKITE_PULL_REQUEST_BASE_BRANCH": "main",
}


@pytest.mark.parametrize(
    "labels", ["ready", "nightly-test", "ready,nightly-test", "bug,ready"]
)
def test_pr_uploads_one_cpu_suite(repo, labels):
    plan = skip_docs.plan({**PR, "BUILDKITE_PULL_REQUEST_LABELS": labels})
    assert [step["key"] for step in plan["steps"]] == [
        "build",
        "upload-precheck-pipeline",
    ]
    assert [job["key"] for job in plan["steps"][0]["steps"]] == [
        "build-rust-fast",
        "build-wheel-fast",
    ]


@pytest.mark.parametrize("labels", [None, "", "bug", "not-ready,nightly-test-extra"])
def test_missing_test_label_blocks_before_l1(repo, labels):
    env = PR.copy()
    if labels is not None:
        env["BUILDKITE_PULL_REQUEST_LABELS"] = labels
    with pytest.raises(SystemExit, match="ready or nightly-test"):
        skip_docs.plan(env)


def test_main_push_docs_and_schedule(monkeypatch, repo):
    main = {"BUILDKITE_BRANCH": "main"}
    assert skip_docs.plan(main) is None
    monkeypatch.setattr(skip_docs, "docs_only_change", lambda env: True)
    assert skip_docs.plan(QUEUE) is None
    assert skip_docs.plan(PR) is None
    for override in ({"NIGHTLY": "1"}, {"BUILDKITE_SOURCE": "schedule"}):
        plan = skip_docs.plan({**main, **override})
        assert keys(plan) == {"build", "image-build", "upload-nightly-pipeline"}
        assert [job["key"] for job in plan["steps"][0]["steps"]] == [
            "build-rust-full",
            "build-wheel-full",
        ]
