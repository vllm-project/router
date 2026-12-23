"""Load router_policy perf case JSON (self-contained: runtime + workers + router)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from functools import cache
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from tests.python.e2e.perf.path import get_perf_results_dir, get_perf_run_dir

RUN_SUFFIX_ENV = "AGENTX_RUN_SUFFIX"

# Dashboard copies results/ only; run/ keeps replay rows and snapshots (see README).
PERF_RESULTS_DIR = get_perf_results_dir("router_policy")
PERF_RUN_DIR = get_perf_run_dir("router_policy")

MODEL_ENV = "MODEL"
PYTHON_ENV_KEYS = ("AGENTX_PYTHON", "PYTHON")

_DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
_DEFAULT_MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
_DEFAULT_MODEL_FILES = (
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
)

_PATH_KEYS = (
    "trace_path",
    "replay_config",
    "openssl_lib_dir",
)

# CI image (docker/Dockerfile.ci): vllm-router is copied to /usr/local/bin.
_ROUTER_BIN = "vllm-router"

# The launcher supplies these arguments from the model, ports and worker roles.
_LAUNCH_ARGS = {"binary", "host", "port"}
_ROUTER_ARGS = _LAUNCH_ARGS | {
    "worker_urls",
    "prefill",
    "decode",
    "kv_connector",
    "vllm_pd_disaggregation",
    "prometheus_host",
    "prometheus_port",
}
_WORKER_ARGS = _LAUNCH_ARGS | {
    "model",
    "served_model_name",
    "grpc_port",
    "handshake_port",
    "kv_events_config",
    "kv_transfer_config",
    "cli",
}


def _abs_repo_path(raw: str, repo: Path) -> Path:
    text = raw.strip()
    if not text:
        raise ValueError("empty path")
    path = Path(text).expanduser()
    return path if path.is_absolute() else (repo / path).resolve()


def _vllm_rs_bin() -> str:
    """Engine binary shipped inside the vllm package installed by Dockerfile.ci.

    That image does not put ``vllm-rs`` on ``PATH``. The file sits next to
    ``vllm/__init__.py``.
    """

    try:
        import vllm
    except ImportError as exc:
        raise RuntimeError(
            "vllm is not installed in this Python env; "
            "the CI image installs vllm==0.30.0"
        ) from exc
    candidate = Path(vllm.__file__).resolve().parent / "vllm-rs"
    if not candidate.is_file():
        raise RuntimeError(f"vllm-rs is not in the installed vllm package: {candidate}")
    return str(candidate)


def _repo_root() -> Path:
    """vllm-router checkout root (``router_policy/case_loader.py`` → five levels up)."""

    return Path(__file__).resolve().parents[5]


def _env_first(*keys: str) -> str:
    for key in keys:
        val = os.environ.get(key, "").strip()
        if val:
            return val
    return ""


def _resolve_python(case_value: str, repo: Path) -> str:
    if pinned := _env_first(*PYTHON_ENV_KEYS):
        return pinned
    val = (case_value or "").strip()
    if val in ("", "python"):
        # Same interpreter as pytest (no absolute path in JSON).
        return sys.executable
    if "/" in val or "\\" in val:
        return str(_abs_repo_path(val, repo))
    found = shutil.which(val)
    return found if found else val


def packaged_replay_agentx_yaml(trace_type: str = "tracelab") -> Path:
    """Replay template for the selected adapter in pip-installed ``agentinfer``."""

    templates = {"tracelab": "replay_tracelab.yaml", "agentX": "replay_agentX.yaml"}
    if trace_type not in templates:
        raise ValueError(f"unsupported router policy trace type: {trace_type}")
    filename = templates[trace_type]

    try:
        import agentinfer
    except ImportError as exc:
        raise RuntimeError(
            "agentinfer is not installed in this Python env "
            f"({sys.executable}); pip install the agentinfer wheel before running "
            "router_policy perf"
        ) from exc

    package_root = Path(agentinfer.__file__).resolve().parent
    for relative in (
        Path("agentbench/configs") / filename,
        Path("agentinfer/agentbench/configs") / filename,
    ):
        candidate = package_root / relative
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"{filename} not found under installed agentinfer ({package_root})"
    )


def load_case(case_file: Path) -> dict[str, Any]:
    case = json.loads(case_file.read_text(encoding="utf-8-sig"))
    if not isinstance(case, dict):
        raise ValueError(f"case root must be an object: {case_file}")
    return case


def prepare_trace(
    trace_path: Path,
    *,
    out_dir: Path,
    trace_type: str = "tracelab",
    expected_sha256: str = "",
) -> Path:
    """Verify pinned data or resolve an unpinned TraceLab URL override."""

    url = (
        _env_first("TRACELAB_JSONL_URL")
        if trace_type == "tracelab" and not expected_sha256
        else ""
    )
    if not url:
        if not trace_path.is_file():
            label = "AgentX" if trace_type == "agentX" else "TraceLab"
            raise FileNotFoundError(f"{label} replay file does not exist: {trace_path}")
        if trace_type == "agentX" and not expected_sha256:
            raise ValueError("AgentX replay requires runtime.trace_sha256")
        if expected_sha256:
            body = trace_path.read_bytes().replace(b"\r\n", b"\n")
            actual = hashlib.sha256(body).hexdigest()
            if actual != expected_sha256:
                raise ValueError(
                    f"{trace_type} trace SHA256 mismatch: expected {expected_sha256}, got {actual}"
                )
        return trace_path

    out_dir.mkdir(parents=True, exist_ok=True)
    destination = out_dir / "trace.jsonl"
    with tempfile.NamedTemporaryFile(
        dir=out_dir, suffix=".download", delete=False
    ) as temp:
        temporary = Path(temp.name)
    try:
        with urlopen(url, timeout=60) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def _validate_model_snapshot(
    snapshot: Path, *, expected_files: tuple[str, ...] = ()
) -> None:
    required = {"config.json", *expected_files}

    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index = snapshot / name
        if index.is_file():
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            if not weight_map:
                raise ValueError(f"Empty weight map in {index}")
            required.update(weight_map.values())
            break

    missing = {name for name in required if not (snapshot / name).is_file()}
    if not any(
        file.is_file()
        for pattern in ("*.safetensors", "*.bin", "*.pt")
        for file in snapshot.glob(pattern)
    ):
        missing.add("model weights")
    if "tokenizer.json" not in required and not any(
        file.is_file()
        for pattern in ("tokenizer.json", "tekken.json", "tiktoken.model", "*.tiktoken")
        for file in snapshot.glob(pattern)
    ):
        missing.add("tokenizer file")
    if missing:
        raise FileNotFoundError(
            f"Incomplete model snapshot {snapshot}: {', '.join(sorted(missing))}"
        )


@cache
def _hub_model_files(model: str) -> tuple[str, tuple[str, ...]]:
    """Resolve the revision and file list once per model in the pytest process."""
    from huggingface_hub import HfApi

    info = HfApi().model_info(model, expand=["sha", "siblings"])
    if not info.sha or not info.siblings:
        raise RuntimeError(f"Cannot determine the revision and files for model {model}")
    return info.sha, tuple(file.rfilename for file in info.siblings)


def prepare_model(model: str) -> Path:
    """Resolve a local snapshot before the worker processes start."""
    snapshot = Path(model).expanduser()
    if snapshot.is_dir():
        _validate_model_snapshot(snapshot)
        return snapshot.resolve()

    from huggingface_hub import snapshot_download, try_to_load_from_cache
    from huggingface_hub.errors import LocalEntryNotFoundError

    if model == _DEFAULT_MODEL:
        revision, expected_files = _DEFAULT_MODEL_REVISION, _DEFAULT_MODEL_FILES
    else:
        revision, expected_files = _hub_model_files(model)
    cached_config = try_to_load_from_cache(model, "config.json", revision=revision)
    if isinstance(cached_config, str):
        snapshot = Path(cached_config).parent
        try:
            _validate_model_snapshot(snapshot, expected_files=expected_files)
        except FileNotFoundError:
            pass
        else:
            return snapshot.resolve()

    print(f"[router_policy] Downloading {model}@{revision}", flush=True)
    for attempt in range(2):
        try:
            snapshot = Path(snapshot_download(repo_id=model, revision=revision))
            _validate_model_snapshot(snapshot, expected_files=expected_files)
            break
        except (LocalEntryNotFoundError, FileNotFoundError) as exc:
            if attempt:
                raise
            print(
                f"[router_policy] Retrying model download in 3 seconds: {exc}",
                flush=True,
            )
            time.sleep(3)
    return snapshot.resolve()


def resolve_runtime(case: dict[str, Any]) -> dict[str, Any]:
    """Expand repo-relative paths; keep Hugging Face ``model`` id as-is."""

    raw = case.get("runtime")
    if not isinstance(raw, dict):
        raise RuntimeError(f"case {case.get('id', '?')} missing runtime object")

    repo = _repo_root()
    rt: dict[str, Any] = dict(raw)

    case_id = str(case.get("id", "?"))
    model = (
        _env_first(MODEL_ENV) or (rt.get("model") or rt.get("model_path") or "").strip()
    )
    if not model:
        raise RuntimeError(
            f"case {case_id}: set export {MODEL_ENV}=... or runtime.model in JSON"
        )
    rt["model"] = model
    rt["served_model_name"] = (
        _env_first("VLLM_ROUTER_MODEL")
        or (rt.get("served_model_name") or model).strip()
    )

    rt["router_binary"] = _ROUTER_BIN
    rt["vllm_rs"] = (
        "" if case.get("workers", {}).get("protocol") == "http" else _vllm_rs_bin()
    )

    for key in _PATH_KEYS:
        val = str(rt.get(key, "") or "").strip()
        if not val:
            if key == "trace_path":
                raise RuntimeError(f"case {case_id}: runtime.{key} is required")
            continue
        rt[key] = str(_abs_repo_path(val, repo))

    replay_override = str(rt.get("replay_config") or "").strip()
    if replay_override:
        rt["replay_config_path"] = str(_abs_repo_path(replay_override, repo))
    else:
        # Resolved in cell bootstrap (same env as runtime.python), not at pytest import.
        rt["replay_config_path"] = ""

    rt["python"] = _resolve_python(str(rt.get("python") or ""), repo)
    return rt


@dataclass(frozen=True)
class RouterPolicyCase:
    """One router_policy case, same role as grpc ``BackendCaseFile``."""

    path: Path
    id: str
    scenario: str
    model: str
    served_model_name: str
    python: str
    vllm_rs: str
    router_bin: str
    perf_work_root: Path
    trace_path: Path
    trace_type: str
    trace_sha256: str
    sample_seed: int
    endpoint: str
    replay_config: Path
    agent_infer: Path | None
    openssl_lib_dir: str
    policy: str
    task_num: int
    concurrency: int
    worker_count: int
    prefill_count: int
    gap_scale: float
    max_inflight: int
    stall_secs: int
    idle_secs: int
    task_stagger: float
    task_waves: bool
    per_worker: dict[str, Any]
    router: dict[str, Any]
    kv_retention_ttl_seconds: float | None = None
    # Only the paired test sets this. CLI options alone never change publication.
    program_arm: str | None = None


def concurrency_levels(case: dict[str, Any]) -> list[int]:
    """``benchmark_params.max-concurrency`` as a list, or one integer."""

    raw = (case.get("benchmark_params") or {}).get("max-concurrency", 8)
    if isinstance(raw, list):
        if not raw:
            raise RuntimeError("benchmark_params.max-concurrency is empty")
        return [int(level) for level in raw]
    return [int(raw)]


def case_at_concurrency(case: dict[str, Any], concurrency: int) -> dict[str, Any]:
    """Copy a scenario JSON and pin one concurrency.

    Each scenario/concurrency pair needs its own output directory so cells
    from the same JSON do not overwrite each other's replay files.
    """

    stamped = dict(case)
    bench = dict(case.get("benchmark_params") or {})
    bench["max-concurrency"] = int(concurrency)
    stamped["benchmark_params"] = bench
    router = case.get("router_params") or {}
    scenario = str(case.get("id") or router.get("policy") or "router_policy")
    stamped["scenario"] = scenario
    stamped["id"] = f"c{int(concurrency)}-{scenario}"
    return stamped


def load_router_policy_case(
    case_file: Path, *, concurrency: int | None = None
) -> RouterPolicyCase:
    """Load one case JSON into ``RouterPolicyCase``."""

    raw = load_case(case_file)
    levels = concurrency_levels(raw)
    if concurrency is None:
        if len(levels) == 1:
            concurrency = levels[0]
        else:
            raise RuntimeError(f"{case_file}: pass concurrency; file lists {levels}")
    elif int(concurrency) not in levels:
        raise RuntimeError(f"{case_file}: concurrency {concurrency} not in {levels}")
    raw = case_at_concurrency(raw, int(concurrency))
    bench = raw.get("benchmark_params") or {}
    workers = raw.get("workers") or {}
    per_worker = dict(workers.get("per_worker") or {})
    router = dict(raw.get("router_params") or {})
    case_id = str(raw["id"])
    policy = str(router.get("policy") or raw.get("router_policy") or raw["scenario"])
    worker_count = int(workers.get("count", 4))
    prefill_count = int(workers.get("prefill_count", 0))
    if not 0 <= prefill_count < worker_count:
        raise ValueError(
            f"{case_id}: invalid prefill_count {prefill_count} for {worker_count} workers"
        )
    protocol = router.get("protocol", "grpc")
    if workers.get("protocol", "grpc") != protocol or protocol not in {"http", "grpc"}:
        raise ValueError(f"{case_id}: worker and router protocols must match")
    if protocol == "http" and policy != "cache_aware":
        raise ValueError(f"{case_id}: HTTP replay supports cache_aware only")
    if router.get("enable_program_scheduling") and protocol != "http":
        raise ValueError(f"{case_id}: Program replay requires HTTP")
    if prefill_count and int(per_worker.get("cpu_kv_bytes", 0)):
        raise ValueError(f"{case_id}: PD requires GPU KV transfer")
    for section, options, reserved in (
        ("router_params", router, _ROUTER_ARGS),
        ("workers.per_worker", per_worker, _WORKER_ARGS),
    ):
        for key in options:
            if not key.isidentifier() or key in reserved:
                raise ValueError(f"{case_id}: invalid or reserved {section}.{key}")
    task_stagger = float(bench.get("task_stagger", 0))
    task_waves = bool(bench.get("task_waves", False))
    if task_waves and task_stagger > 0:
        raise ValueError(f"{case_id}: task_waves and task_stagger cannot be combined")
    runtime = resolve_runtime(raw)
    replay_path = str(runtime.get("replay_config_path") or "").strip()
    trace_type = str(runtime.get("trace_type") or "tracelab")
    agent_infer = str(runtime.get("agent_infer") or "").strip()
    return RouterPolicyCase(
        path=case_file,
        id=case_id,
        scenario=str(raw["scenario"]),
        model=runtime["model"],
        served_model_name=runtime["served_model_name"],
        python=runtime["python"],
        vllm_rs=runtime["vllm_rs"],
        router_bin=runtime["router_binary"],
        perf_work_root=PERF_RUN_DIR,
        trace_path=Path(runtime["trace_path"]),
        trace_type=trace_type,
        trace_sha256=str(runtime.get("trace_sha256") or ""),
        sample_seed=int(runtime.get("sample_seed", 0)),
        endpoint=str(
            runtime.get("endpoint")
            or ("/v1/completions" if trace_type == "agentX" else "/v1/chat/completions")
        ),
        replay_config=Path(replay_path)
        if replay_path
        else packaged_replay_agentx_yaml(trace_type),
        agent_infer=Path(agent_infer) if agent_infer else None,
        openssl_lib_dir=str(runtime.get("openssl_lib_dir") or ""),
        policy=policy,
        task_num=int(bench.get("task-num", 128)),
        concurrency=int(bench.get("max-concurrency", 8)),
        worker_count=worker_count,
        prefill_count=prefill_count,
        gap_scale=float(bench.get("gap_scale", 0.0)),
        max_inflight=int(bench.get("max_inflight", 1)),
        stall_secs=int(bench.get("stall_secs", 900)),
        idle_secs=int(bench.get("idle_secs", 120)),
        task_stagger=task_stagger,
        task_waves=task_waves,
        kv_retention_ttl_seconds=bench.get("kv_retention_ttl_seconds"),
        per_worker=per_worker,
        router=router,
    )


def cell_run_suffix(*, run_suffix: str | None = None) -> str:
    """Run id for artifact dirs (local time, seconds resolution).

    Re-use one suffix for a whole pytest matrix via ``export AGENTX_RUN_SUFFIX=…``.
    """

    if run_suffix:
        return run_suffix
    from_env = os.environ.get(RUN_SUFFIX_ENV)
    if from_env:
        return from_env
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def cell_output_dir(case: dict[str, Any], *, run_suffix: str | None = None) -> Path:
    cell_id = str(case["id"])
    suffix = cell_run_suffix(run_suffix=run_suffix)
    return PERF_RUN_DIR / f"{cell_id}-{suffix}"


def router_policy_result_path(
    scenario: str, concurrency: int, task_num: int, run_suffix: str
) -> Path:
    """``results/perf/router_policy/<scenario>_<stamp>/c<concurrency>_t<task_num>.json``."""

    return (
        PERF_RESULTS_DIR
        / f"{scenario}_{run_suffix}"
        / f"c{int(concurrency)}_t{int(task_num)}.json"
    )
