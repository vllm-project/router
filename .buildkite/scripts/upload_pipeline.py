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
match no changed files. A dependency is a file path or a directory ending in
``/``. Steps without dependencies and builds without a verified diff run.

Usage:
  python3 .buildkite/scripts/upload_pipeline.py .buildkite/test-ready.yml
  python3 .buildkite/scripts/upload_pipeline.py --upload --filter-pr-changes .buildkite/test-ready.yml
"""

from __future__ import annotations

import argparse
import copy
import os
import shlex
import subprocess
import sys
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
SHARED_GPU_DEVICE_COUNT_CHECK = (
    "import os, sys; from pathlib import Path; "
    'expected = int(os.environ["AMD_CI_GPU_COUNT"]); '
    'actual = len(list(Path("/dev/dri").glob("renderD*"))); '
    "sys.exit(0 if actual == expected else "
    'f"shared GPU device count mismatch: expected {expected}, got {actual}")'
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


def check_resource_env(env: dict[str, Any]) -> None:
    # Pipeline env is inherited by every step, including legacy two-host jobs.
    if any(
        key in env
        for key in (
            "ROCM_CI_HOST_SCOPE",
            "AMD_CI_NODES",
            "AMD_CI_GPU_COUNT",
            "AMD_CI_EXCLUSIVE",
        )
    ):
        raise SystemExit("declare job resources instead of resource environment variables")


def job_resources(step: dict[str, Any]) -> tuple[int, int, bool] | None:
    """Read the job's sole resource declaration; absent means the original lane."""
    if "shared_gpu_count" in step:
        raise SystemExit("shared_gpu_count is unsupported; use resources")
    if "resources" not in step:
        return None
    request = step.pop("resources")
    if not isinstance(request, dict) or set(request) - {
        "nodes",
        "gpus_per_node",
        "exclusive",
    }:
        raise SystemExit("resources supports nodes, gpus_per_node and exclusive only")
    nodes, count = request.get("nodes", 1), request.get("gpus_per_node")
    if type(nodes) is not int or nodes not in (1, 2):
        raise SystemExit("resources.nodes must be 1 or 2")
    if type(count) is not int or not 1 <= count <= 64 or "mirror_hardwares" not in step:
        raise SystemExit(
            "GPU count must be a positive integer on a hardware-preset step"
        )
    exclusive = request.get("exclusive", False)
    if type(exclusive) is not bool:
        raise SystemExit("resources.exclusive must be a boolean")
    return nodes, count, exclusive


def shared_pair_step(merged: dict[str, Any], count: int, minutes: int) -> None:
    """The host hook owns allocation; a raw-host harness consumes the two grants."""
    if merged.get("plugins"):
        raise SystemExit(
            "two-node sharing requires the paired host preset without plugins"
        )
    merged["env"] = {
        **merged.get("env", {}),
        "AMD_CI_NODES": "2",
        "AMD_CI_GPU_COUNT": str(count),
    }
    wrap_command(
        merged,
        minutes,
        ': "$${AMD_CI_JOB_LEASE:?two-node admission hook is missing}" &&\n',
    )


def shared_rocm_step(
    merged: dict[str, Any], count: int, execution_minutes: int
) -> None:
    """Opt-in client of the host's GPU lease hook; never allocate in a PR script."""
    plugins = merged.get("plugins", [])
    if len(plugins) != 1 or set(plugins[0]) != {"docker#v5.14.0"}:
        raise SystemExit("shared GPU admission requires the Docker v5.14.0 preset")
    plugin = plugins[0]["docker#v5.14.0"]
    for key in ("devices", "privileged", "ipc", "shm-size"):
        plugin.pop(key, None)
    environment = plugin.get("environment", [])
    if not isinstance(environment, list) or not all(
        isinstance(e, str) for e in environment
    ):
        raise SystemExit("shared Docker environment must be a list of strings")
    plugin["environment"] = list(
        dict.fromkeys(
            [
                *environment,
                "AMD_CI_GPU_LEASE_ID",
                "AMD_CI_GPU_COUNT",
            ]
        )
    )
    merged["env"] = {
        **merged.get("env", {}),
        "AMD_CI_NODES": "1",
        "AMD_CI_GPU_COUNT": str(count),
    }
    wrap_command(
        merged,
        execution_minutes,
        ': "$${AMD_CI_GPU_LEASE_ID:?shared GPU admission hook is missing}" &&\n'
        f"python3 -c {shlex.quote(SHARED_GPU_DEVICE_COUNT_CHECK)} &&\n",
    )


def wrap_command(merged: dict[str, Any], minutes: int, preflight: str) -> None:
    if "command" in merged and "commands" in merged:
        raise SystemExit("step must use command or commands, not both")
    command_key = "commands" if "commands" in merged else "command"
    command = merged.pop(command_key, None)
    if isinstance(command, list) and all(isinstance(c, str) for c in command):
        command = "\n".join(command)
    if not isinstance(command, str) or not command.strip():
        raise SystemExit("step requires a non-empty command")
    merged["command"] = (
        preflight
        + f"timeout --signal=TERM --kill-after=60s {minutes * 60} "
        + f"bash -euo pipefail -c {shlex.quote(command)}"
    )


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
            dependencies = step.pop("source_file_dependencies")
            if (
                not isinstance(dependencies, list)
                or not dependencies
                or any(not isinstance(path, str) or not path.strip() for path in dependencies)
            ):
                raise SystemExit(
                    f"source_file_dependencies must be a non-empty list of paths "
                    f"in step {_step_label(step)!r}"
                )
            if changed_files is not None and not any(
                path == dependency
                or (dependency.endswith("/") and path.startswith(dependency))
                for path in changed_files
                for dependency in dependencies
            ):
                print(
                    f"Skipping {_step_label(step)!r}: no matching changes", file=sys.stderr
                )
                continue
        nested = step.get("steps")
        if isinstance(nested, list):
            step["steps"] = expand_steps(nested, presets, changed_files)
            if nested and not step["steps"]:
                continue
        request = job_resources(step)
        nodes, shared_count, exclusive = request if request else (2, None, True)
        command_minutes = step.pop("command_timeout_in_minutes", None)
        if command_minutes is not None and (
            type(command_minutes) is not int
            or command_minutes < 1
            or "mirror_hardwares" not in step
        ):
            raise SystemExit("command_timeout_in_minutes must be positive on a preset step")
        execution_minutes = step.pop("shared_gpu_timeout_in_minutes", None)
        if execution_minutes is not None and (
            type(execution_minutes) is not int
            or execution_minutes < 1
            or shared_count is None
        ):
            raise SystemExit(
                "shared_gpu_timeout_in_minutes must be a positive integer "
                "on a resources step"
            )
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
        if "env" in preset:
            step_env = step.get("env", {})
            if not isinstance(step_env, dict):
                raise SystemExit(f"step {label!r} env must be a mapping")
            for key, value in preset["env"].items():
                if key in step_env and step_env[key] != value:
                    raise SystemExit(f"step {label!r} overrides hardware env {key!r}")
            merged["env"] = {**step_env, **preset["env"]}
        required_nodes = merged.pop("required_nodes", None)
        if "required_nodes" in step:
            raise SystemExit("required_nodes belongs to the hardware preset")
        if required_nodes is not None and (
            type(required_nodes) is not int or required_nodes not in (1, 2)
        ):
            raise SystemExit("preset required_nodes must be 1 or 2")
        if request and required_nodes is not None and nodes != required_nodes:
            raise SystemExit(
                f"hardware preset {name!r} requires {required_nodes} nodes"
            )
        backend = preset.get("resource_backend")
        merged.pop("resource_backend", None)
        if "resource_backend" in step:
            raise SystemExit("resource_backend belongs to the hardware preset")
        env = merged.get("env", {})
        if not isinstance(env, dict):
            raise SystemExit("step env must be a mapping")
        check_resource_env(env)
        if backend == "rocm" and request is None:
            merged["env"] = {**env, "AMD_CI_NODES": "2"}
        if request:
            if backend != "rocm":
                raise SystemExit("hardware preset does not support job resources")
            merged["env"] = {
                **env,
                "AMD_CI_NODES": str(request[0]),
                "AMD_CI_GPU_COUNT": str(request[1]),
                "AMD_CI_EXCLUSIVE": str(exclusive).lower(),
            }
        if CUDA_HF_TOKEN_ENV in _preset_env_names(preset):
            _prepend_hf_token_export(merged)
        if "retry" in step:
            merged["retry"] = step["retry"]
        if not exclusive and shared_count is not None:
            if execution_minutes is None:
                execution_minutes = command_minutes or merged.get("timeout_in_minutes", 60)
            if type(execution_minutes) is not int or execution_minutes < 1:
                raise SystemExit(
                    "shared GPU execution timeout must be a positive integer"
                )
            # Separate lease wait and setup from the single workload deadline.
            merged["timeout_in_minutes"] = execution_minutes + 360 + 30
            if nodes == 1:
                shared_rocm_step(merged, shared_count, execution_minutes)
            else:
                shared_pair_step(merged, shared_count, execution_minutes)
        elif command_minutes is not None:
            wrap_command(merged, command_minutes, "")
        expanded.append(merged)
    return expanded


def render(pipeline_path: Path, *, changed_files: list[str] | None = None) -> str:
    doc = yaml.safe_load(pipeline_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("steps"), list):
        raise SystemExit(f"{pipeline_path} has no steps list")
    doc = dict(doc)
    check_resource_env(doc.get("env") or {})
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
        if pull_request.isdecimal():
            changed_files = resolve_changed_files(os.environ)
        else:
            print("Skipping PR path filtering for a non-PR build.", file=sys.stderr)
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
