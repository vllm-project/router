"""Resolve the changed files for a Buildkite pull request or merge queue."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Mapping

ROOT = Path(__file__).resolve().parents[2]


def git_raw(*args: str) -> bytes:
    """Preserve path bytes, including CR/LF and non-UTF-8 filenames."""
    return subprocess.check_output(["git", *args], cwd=ROOT)


def git(*args: str) -> str:
    """Read scalar git results, such as commit SHAs."""
    return git_raw(*args).decode("utf-8").rstrip("\n")


def resolve_changed_files(env: Mapping[str, str]) -> list[str] | None:
    """Return the complete build diff when it can be used to filter CI."""
    pr = env.get("BUILDKITE_PULL_REQUEST", "false")
    base = env.get("BUILDKITE_PULL_REQUEST_BASE_BRANCH", "")
    # Explicit nightly requests should still exercise the full pipeline.
    if env.get("NIGHTLY") == "1" or env.get("BUILDKITE_SOURCE") == "schedule":
        return None
    try:
        if env.get("BUILDKITE_MERGE_QUEUE_BASE_BRANCH"):
            ancestor = env.get("BUILDKITE_MERGE_QUEUE_BASE_COMMIT", "")
            if not ancestor:
                return None
            # Confirm the recorded queue base belongs to the proposed merge.
            ancestor = git("rev-parse", "--verify", f"{ancestor}^{{commit}}")
            git("merge-base", "--is-ancestor", ancestor, "HEAD")
        elif pr.isdecimal() and base:
            git("check-ref-format", "--branch", base)
            # Always fetch the target: agent refs can be missing or stale.
            git("fetch", "--no-tags", "origin", f"refs/heads/{base}")
            ancestor = git("merge-base", "FETCH_HEAD", "HEAD")
        else:
            # HEAD^1 only covers the last commit, not necessarily the full push.
            # Without a verified webhook `before` SHA, do not skip branch CI.
            return None
        # Include both paths of a rename so moving a file still matches its old directory.
        changed = git_raw("diff", "--name-only", "--no-renames", "-z", ancestor, "HEAD")
        files = [
            path.decode("utf-8", errors="surrogateescape")
            for path in changed.split(b"\0")
            if path
        ]
        return files or None
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        print(
            f"Running full CI because the change diff could not be resolved ({exc}).",
            file=sys.stderr,
            flush=True,
        )
        return None
