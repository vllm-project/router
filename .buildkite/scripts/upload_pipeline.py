#!/usr/bin/env python3
"""Expand ``mirror_hardwares`` presets and optionally upload the pipeline.

An explicit name such as ``mirror_hardwares: l4_4`` is replaced with that
entry from ``ci_mirror_hardwares.yml`` (``agents``, ``plugins``, and the shared
hardware ``retry``). A step-level ``retry`` replaces the complete preset policy.
A preset that injects ``VLLM_CI_HF_TOKEN`` also gets a shell export of
``HF_TOKEN`` from that value. A build-level ``HF_TOKEN`` would override a pod
env entry of the same name, so the secret stays under the alias until the job
shell runs.

With ``--filter-pr-changes``, omit steps whose ``source_file_dependencies``
match no changed files. Use exact paths, directories ending in ``/``, or a
filename glob within one directory. Steps without dependencies and builds
without a verified diff run.

Usage:
  python3 .buildkite/scripts/upload_pipeline.py .buildkite/test-ready.yml
  python3 .buildkite/scripts/upload_pipeline.py --upload --filter-pr-changes .buildkite/test-ready.yml
"""

from __future__ import annotations

import argparse
import copy
import os
import subprocess
import sys
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import yaml

from changed_files import resolve_changed_files

BUILDKITE_DIR = Path(__file__).resolve().parent.parent
HARDWARE_PATH = BUILDKITE_DIR / "ci_mirror_hardwares.yml"
# ``$$`` survives Buildkite upload interpolation as a single ``$``.
CUDA_HF_TOKEN_ENV = "VLLM_CI_HF_TOKEN"
CUDA_HF_TOKEN_EXPORT = (
    f'if [ -n "$${{{CUDA_HF_TOKEN_ENV}:-}}" ]; then export HF_TOKEN="$${{{CUDA_HF_TOKEN_ENV}}}"; fi'
)


class _Dumper(yaml.SafeDumper):
    """Keep wait steps as ``~`` and do not emit shared anchors."""

    def ignore_aliases(self, data: Any) -> bool:
        return True


def _represent_none(dumper: yaml.SafeDumper, _data: Any) -> Any:
    return dumper.represent_scalar("tag:yaml.org,2002:null", "~")


_Dumper.add_representer(type(None), _represent_none)


def load_presets() -> dict[str, dict[str, Any]]:
    if not HARDWARE_PATH.is_file():
        raise SystemExit(f"missing mirror_hardwares registry: {HARDWARE_PATH}")
    doc = yaml.safe_load(HARDWARE_PATH.read_text(encoding="utf-8"))
    presets = doc.get("mirror_hardwares") if isinstance(doc, dict) else None
    if not isinstance(presets, dict) or not presets:
        raise SystemExit(f"mirror_hardwares must be a non-empty mapping in {HARDWARE_PATH}")
    return presets


def _step_label(step: dict[str, Any]) -> str:
    label = step.get("label") or step.get("key") or "<unlabeled>"
    return str(label)


def _preset_env_names(preset: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    plugins = preset.get("plugins")
    if not isinstance(plugins, list):
        return names
    for plugin in plugins:
        if not isinstance(plugin, dict):
            continue
        for spec in plugin.values():
            if not isinstance(spec, dict):
                continue
            pod = spec.get("podSpec")
            if not isinstance(pod, dict):
                continue
            containers = pod.get("containers")
            if not isinstance(containers, list):
                continue
            for container in containers:
                if not isinstance(container, dict):
                    continue
                env = container.get("env")
                if not isinstance(env, list):
                    continue
                for item in env:
                    if isinstance(item, dict) and isinstance(item.get("name"), str):
                        names.add(item["name"])
    return names


def _prepend_hf_token_export(merged: dict[str, Any]) -> None:
    """Restore ``HF_TOKEN`` after Buildkite has merged build-level env."""
    key = "commands" if "commands" in merged else "command"
    existing = merged.get(key)
    if isinstance(existing, list):
        merged[key] = [CUDA_HF_TOKEN_EXPORT, *existing]
    elif existing is None:
        merged[key] = [CUDA_HF_TOKEN_EXPORT]
    else:
        merged[key] = [CUDA_HF_TOKEN_EXPORT, existing]


def _matches_dependency(path: str, dependency: str) -> bool:
    if dependency.endswith("/"):
        return path.startswith(dependency)
    if "*" not in dependency:
        return path == dependency
    # Keep shared helpers such as perf/*.py separate from individual suites.
    directory, _, name = path.rpartition("/")
    parent, _, pattern = dependency.rpartition("/")
    return directory == parent and fnmatchcase(name, pattern)


def _matches_step(step: dict[str, Any], changed_files: list[str] | None) -> bool:
    dependencies = step["source_file_dependencies"]
    if (
        not isinstance(dependencies, list)
        or not dependencies
        or any(not isinstance(path, str) or not path.strip() for path in dependencies)
    ):
        raise SystemExit(
            f"source_file_dependencies must be a non-empty list of paths "
            f"in step {_step_label(step)!r}"
        )
    return changed_files is None or any(
        _matches_dependency(path, dependency)
        for path in changed_files
        for dependency in dependencies
    )


def _any_dependency_match(steps: list[Any], changed_files: list[str]) -> bool:
    for step in steps:
        if not isinstance(step, dict):
            continue
        if "source_file_dependencies" in step:
            if _matches_step(step, changed_files):
                return True
            continue
        nested = step.get("steps")
        if isinstance(nested, list) and _any_dependency_match(nested, changed_files):
            return True
    return False


def expand_steps(
    steps: list[Any],
    presets: dict[str, dict[str, Any]],
    changed_files: list[str] | None = None,
) -> list[Any]:
    expanded: list[Any] = []
    for step in steps:
        if not isinstance(step, dict):
            expanded.append(step)
            continue
        step = dict(step)
        if "source_file_dependencies" in step:
            matches = _matches_step(step, changed_files)
            del step["source_file_dependencies"]
            if not matches:
                print(
                    f"Skipping {_step_label(step)!r}: no matching changes", file=sys.stderr
                )
                continue
        nested = step.get("steps")
        if isinstance(nested, list):
            step["steps"] = expand_steps(nested, presets, changed_files)
            if nested and not step["steps"]:
                continue
        if "mirror_hardwares" not in step:
            expanded.append(step)
            continue

        name = step["mirror_hardwares"]
        label = _step_label(step)
        if not isinstance(name, str) or not name.strip():
            raise SystemExit(f"mirror_hardwares must be a preset name in step {label!r}")
        if "agents" in step or "plugins" in step:
            raise SystemExit(
                f"step {label!r} sets mirror_hardwares together with agents/plugins; "
                "use mirror_hardwares only"
            )
        preset = presets.get(name)
        if preset is None:
            known = ", ".join(sorted(presets))
            raise SystemExit(f"unknown mirror_hardwares {name!r} in step {label!r}; known: {known}")

        merged = {key: value for key, value in step.items() if key != "mirror_hardwares"}
        merged.update(copy.deepcopy(preset))
        if CUDA_HF_TOKEN_ENV in _preset_env_names(preset):
            _prepend_hf_token_export(merged)
        if "retry" in step:
            merged["retry"] = step["retry"]
        expanded.append(merged)
    return expanded


def render(pipeline_path: Path, *, changed_files: list[str] | None = None) -> str:
    doc = yaml.safe_load(pipeline_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("steps"), list):
        raise SystemExit(f"{pipeline_path} has no steps list")
    nightly = ".buildkite/test-nightly.yml"
    if pipeline_path.name == "test-nightly.yml" and changed_files and nightly in changed_files:
        # A pipeline edit is a fallback only when no other file selects a gated step.
        changed_files = [path for path in changed_files if path != nightly]
        if not _any_dependency_match(doc["steps"], changed_files):
            print("Nightly YAML changed without matching inputs, keeping all jobs.", file=sys.stderr)
            changed_files = None
    doc = dict(doc)
    doc["steps"] = expand_steps(doc["steps"], load_presets(), changed_files)
    return yaml.dump(
        doc,
        Dumper=_Dumper,
        sort_keys=False,
        allow_unicode=True,
        width=1000,
        default_flow_style=False,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pipeline", type=Path, help="Pipeline YAML to expand")
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Pass the expanded YAML to buildkite-agent pipeline upload",
    )
    parser.add_argument(
        "--filter-pr-changes",
        action="store_true",
        help="Omit opted-in steps when the pull request diff has no matching changes",
    )
    args = parser.parse_args(argv)
    changed_files = None
    if args.filter_pr_changes:
        pull_request = os.environ.get("BUILDKITE_PULL_REQUEST", "")
        if not pull_request.isdecimal():
            print("Skipping PR path filtering for a non-PR build.", file=sys.stderr)
        elif args.pipeline.name == "test-nightly.yml" and any(
            os.environ.get(flag) == "1"
            for flag in ("ROCM_ONLY", "RUN_ROCM_XGMI", "RUN_ROCM_RDMA")
        ):
            print("Skipping PR path filtering for explicit ROCm runs.", file=sys.stderr)
        else:
            changed_files = resolve_changed_files(os.environ)
    content = render(args.pipeline, changed_files=changed_files)
    if not args.upload:
        sys.stdout.write(content)
        return 0
    subprocess.run(
        ["buildkite-agent", "pipeline", "upload"],
        input=content,
        text=True,
        check=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
