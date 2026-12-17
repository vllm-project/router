#!/usr/bin/env python3
"""Skip Buildkite builds/tests for documentation-only changes.

PRs and merge queues qualify. Default-branch pushes run full CI because the
bootstrap has no verified pre-push SHA. Nightly and scheduled builds always
run, as do unresolved diffs.
Use a merge-base diff and disable rename detection so moving code into docs
cannot hide the deletion of a source file.
"""

from __future__ import annotations

import os
import subprocess
from typing import Mapping

from changed_files import ROOT, resolve_changed_files


def is_doc(path: str) -> bool:
    return path.startswith("docs/") or path.endswith(".md") or path == "mkdocs.yml"


def docs_only_change(env: Mapping[str, str]) -> bool:
    files = resolve_changed_files(env)
    return files is not None and all(is_doc(path) for path in files)


def main() -> None:
    if os.environ.get("BUILDKITE_GITHUB_EVENT") == "issue_comment":
        from upload_pipeline import main as upload_pipeline

        raise SystemExit(
            upload_pipeline(["--upload", str(ROOT / ".buildkite/bootstrap-upload-steps.yml")])
        )
    if docs_only_change(os.environ):
        print("Docs-only change: skipping Buildkite builds and tests.", flush=True)
        return
    subprocess.run(
        [
            "buildkite-agent",
            "pipeline",
            "upload",
            str(ROOT / ".buildkite/bootstrap-upload-steps.yml"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
