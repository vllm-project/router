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
CUDA_HF_TOKEN_EXPORT = f'if [ -n "$${{{CUDA_HF_TOKEN_ENV}:-}}" ]; then export HF_TOKEN="$${{{CUDA_HF_TOKEN_ENV}}}"; fi'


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
        raise SystemExit(
            f"mirror_hardwares must be a non-empty mapping in {HARDWARE_PATH}"
        )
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
        filtered = "source_file_dependencies" in step
        step = dict(step)
        if "source_file_dependencies" in step:
            dependencies = step.pop("source_file_dependencies")
            if (
                not isinstance(dependencies, list)
                or not dependencies
                or any(
                    not isinstance(path, str) or not path.strip()
                    for path in dependencies
                )
            ):
                raise SystemExit(
                    f"source_file_dependencies must be a non-empty list of paths "
                    f"in step {_step_label(step)!r}"
                )
            if changed_files is not None and not any(
                _matches_dependency(path, dependency)
                for path in changed_files
                for dependency in dependencies
            ):
                print(
                    f"Skipping {_step_label(step)!r}: no matching changes",
                    file=sys.stderr,
                )
                continue
        if "steps" not in step:
            reason = (
                "full run"
                if changed_files is None
                else ("matched path" if filtered else "unfiltered job")
            )
            print(f"Selecting {_step_label(step)!r}: {reason}", file=sys.stderr)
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
            raise SystemExit(
                f"mirror_hardwares must be a preset name in step {label!r}"
            )
        if "agents" in step or "plugins" in step:
            raise SystemExit(
                f"step {label!r} sets mirror_hardwares together with agents/plugins; "
                "use mirror_hardwares only"
            )
        preset = presets.get(name)
        if preset is None:
            known = ", ".join(sorted(presets))
            raise SystemExit(
                f"unknown mirror_hardwares {name!r} in step {label!r}; known: {known}"
            )

        merged = {
            key: value for key, value in step.items() if key != "mirror_hardwares"
        }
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


def is_shared_build_input(path: str) -> bool:
    return path in {
        "Cargo.lock",
        "Cargo.toml",
        "build.rs",
        "pyproject.toml",
        ".buildkite/bootstrap-upload-steps.yml",
        ".buildkite/ci_mirror_hardwares.yml",
        ".buildkite/ci_apt_packages.conf",
        "docker/Dockerfile.ci",
    } or path.startswith((".cargo/", ".buildkite/scripts/"))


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
        help="Omit opted-in steps when the queue diff has no matching changes",
    )
    args = parser.parse_args(argv)
    changed_files = None
    if args.filter_pr_changes:
        if os.environ.get("BUILDKITE_MERGE_QUEUE_BASE_BRANCH"):
            changed_files = resolve_changed_files(os.environ) or None
            if args.pipeline.name == "test-nightly.yml" and any(
                is_shared_build_input(path) for path in changed_files or ()
            ):
                print("Shared build input: selecting all Nightly jobs", file=sys.stderr)
                changed_files = None
        else:
            print("Skipping path filtering outside the merge queue.", file=sys.stderr)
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
