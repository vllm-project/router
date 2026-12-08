"""Hybrid KV-aware case loading and runtime settings.

Each JSON under cases/hybrid_model declares its model, local checkpoint
variable, worker parameters, deployment and cache layout. Set ROUTER_BIN to
an existing Router binary, and VLLM_RS to override the gRPC worker launcher.
GPU IDs come from CUDA_VISIBLE_DEVICES or nvidia-smi.

KV_AWARE_INDEX_SETTLE_SEC controls the post-prime settling interval (default 5).
KV_AWARE_REQUEST_LOG_POLL_SEC bounds request-log and cache-counter waits
(default 60). Logs and generated layouts use pytest's temporary directory.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any


def load_hybrid_kv_aware_cases() -> dict[str, dict[str, Any]]:
    """Load complete hybrid scenarios keyed by filename."""
    directory = Path(__file__).with_name("cases") / "hybrid_model"
    paths = sorted(directory.glob("*.json"))
    if not paths:
        raise ValueError(f"No hybrid KV-aware cases found in {directory}")
    cases = {}
    for path in paths:
        case = json.loads(path.read_text(encoding="utf-8"))
        # A checkpoint can need native metadata while retaining its original
        # remote/cached weights. Resolve the metadata directory beside the case.
        if config_path := case["worker_params"].get("hf_config_path"):
            resolved = (directory / config_path).resolve()
            if not (resolved / "config.json").is_file():
                raise ValueError(f"Missing HF config for {path.stem}: {resolved}")
            case["worker_params"]["hf_config_path"] = str(resolved)
        cases[path.stem] = case
    return cases


def kv_aware_index_settle_sec() -> float:
    raw = os.environ.get("KV_AWARE_INDEX_SETTLE_SEC", "5").strip()
    return float(raw)


def kv_aware_request_log_poll_sec() -> float:
    raw = os.environ.get("KV_AWARE_REQUEST_LOG_POLL_SEC", "60").strip()
    return float(raw)


def _parse_cuda_visible_device_list(raw: str) -> list[int]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        return []
    ids: list[int] = []
    for part in parts:
        if part.isdigit() or (part.startswith("-") and part[1:].isdigit()):
            ids.append(int(part))
        else:
            raise ValueError(f"invalid CUDA_VISIBLE_DEVICES entry {part!r} in {raw!r}")
    return ids


def _machine_physical_gpu_indices() -> list[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES is unset and nvidia-smi failed; "
            "set CUDA_VISIBLE_DEVICES to the available GPU ids"
        ) from exc
    indices = [int(line.strip()) for line in out.splitlines() if line.strip()]
    if not indices:
        raise RuntimeError(
            f"kv_aware e2e needs at least one GPU; nvidia-smi reported {indices!r}"
        )
    return indices


def kv_aware_gpu_pool() -> list[int]:
    """Ordered physical GPU ids available for assigning workers."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is not None and raw.strip():
        pool = _parse_cuda_visible_device_list(raw.strip())
        if not pool:
            raise RuntimeError(
                f"CUDA_VISIBLE_DEVICES={raw!r} does not list any GPU ids"
            )
        return pool
    return _machine_physical_gpu_indices()
