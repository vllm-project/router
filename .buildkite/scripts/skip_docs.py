#!/usr/bin/env python3
"""Select CPU prechecks, verified merge candidates or a full nightly run."""

from __future__ import annotations

import os
import subprocess
from typing import Mapping

import yaml

import queue_entry
from changed_files import ROOT, resolve_changed_files


def is_doc(path: str) -> bool:
    return (
        path.startswith("docs/")
        or path.endswith(".md")
        or path in {"mkdocs.yml", ".github/CODEOWNERS"}
    )


def docs_only_change(env: Mapping[str, str]) -> bool:
    files = resolve_changed_files(env)
    return files is not None and all(is_doc(path) for path in files)


def bootstrap(suites: set[str], snapshot: str | None = None) -> dict:
    path = ROOT / ".buildkite/bootstrap-upload-steps.yml"
    pipeline = yaml.safe_load(path.read_text(encoding="utf-8"))
    steps = {step["key"]: step for step in pipeline["steps"]}
    build = steps["build"]
    variant = "full" if "nightly" in suites else "fast"
    build["steps"] = [
        job
        for job in build["steps"]
        if job.pop("variant", variant) == variant
        and (snapshot or job.get("key") != "queue-rust-tests")
    ]
    selected = [build]
    if suites & {"ready", "nightly"}:
        selected.append(steps["image-build"])
    selected.extend(steps[f"upload-{suite}-pipeline"] for suite in sorted(suites))
    if snapshot:
        # The wait includes dynamically uploaded children, even on a long GPU run.
        selected.extend(
            [
                "wait",
                {
                    "label": "Revalidate merge queue entry",
                    "agents": {"queue": "medium_cpu_queue_premerge"},
                    "env": {"ROUTER_QUEUE_SNAPSHOT": snapshot},
                    "command": "python3 .buildkite/scripts/queue_entry.py",
                },
            ]
        )
    pipeline["steps"] = selected
    return pipeline


def plan(env: Mapping[str, str]) -> dict | None:
    queue = env.get("BUILDKITE_MERGE_QUEUE_BASE_BRANCH")
    branch = env.get("BUILDKITE_BRANCH", "")
    default = env.get("BUILDKITE_PIPELINE_DEFAULT_BRANCH", "main")
    pr = env.get("BUILDKITE_PULL_REQUEST", "false").isdecimal()
    if queue:
        queue_entry.verify_checkout(env)
        if docs_only_change(env):
            return None
        snapshot, labels = queue_entry.admission(env)
        return bootstrap(
            {"nightly" if label == "nightly-test" else label for label in labels},
            snapshot,
        )
    if branch.startswith("gh-readonly-queue/"):
        raise SystemExit("Missing merge queue metadata")
    if env.get("BUILDKITE_SOURCE") == "schedule" or env.get("NIGHTLY") == "1":
        return bootstrap({"nightly"})
    if (
        not pr
        and env.get("BUILDKITE_SOURCE") in {"ui", "api"}
        and any(env.get(flag) == "1" for flag in ("RUN_ROCM_XGMI", "RUN_ROCM_RDMA"))
    ):
        return bootstrap({"nightly"})
    if not pr and branch == default:
        if env.get("BUILDKITE_SOURCE") in {"ui", "api"}:
            # A trusted manual build can still seed the premerge dependency cache.
            return bootstrap({"precheck"})
        return None
    if docs_only_change(env):
        return None
    pipeline = bootstrap({"precheck"})
    if pr and env.get("BUILDKITE_PULL_REQUEST_BASE_BRANCH") == default:
        pipeline["steps"].append(
            {
                "label": "Require ready or nightly-test before queue admission",
                "if": '!(build.pull_request.labels includes "ready") && !(build.pull_request.labels includes "nightly-test")',
                "command": "echo 'Apply ready or nightly-test and rebuild before queueing.' && exit 1",
                "agents": {"queue": "medium_cpu_queue_premerge"},
            }
        )
    return pipeline


def main() -> None:
    pipeline = plan(os.environ)
    if pipeline is None:
        print("Skipping verified docs-only change or default-branch push.", flush=True)
        return
    subprocess.run(
        ["buildkite-agent", "pipeline", "upload"],
        input=yaml.safe_dump(pipeline, sort_keys=False),
        text=True,
        check=True,
    )


if __name__ == "__main__":
    main()
