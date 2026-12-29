"""Start the Rust gRPC mock and a real Router for CPU L1 measurements."""

from __future__ import annotations

import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

from tests.python.e2e.perf.binaries import preflight_router_bin as _preflight_router_bin
from tests.python.e2e.perf.binaries import router_bin as _shared_router_bin
from tests.python.e2e.perf.l1_encode.case_loader import L1Case, bench_max_tokens
from tests.python.helpers.process import (
    RunningProc,
    launch_router,
    launch_worker,
    router_cmd,
)

_TOKENIZER_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "chat_templates/*.jinja",
)


def _progress(msg: str) -> None:
    print(f"[perf] {msg}", file=sys.stderr, flush=True)


def _tokenizer_directory(source: str) -> str:
    path = Path(source).expanduser()
    if path.is_file():
        path = path.parent
    elif not path.is_dir():
        if path.is_absolute():
            raise FileNotFoundError(f"tokenizer directory does not exist: {path}")
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(source, allow_patterns=list(_TOKENIZER_FILES)))
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        if not (path / name).is_file():
            raise FileNotFoundError(f"tokenizer snapshot is missing {name}: {path}")
    return str(path.resolve())


class L1Stack:
    """A CPU mock worker and one Router; L1 mode is fixed for the stack."""

    def __init__(self, case: L1Case, model: str) -> None:
        self.case = case
        self.model = model
        self.router_url = f"http://{case.host}:{case.router_port}"
        self.prometheus_url = f"http://{case.host}:{case.prometheus_port}/metrics"
        self._worker: RunningProc | None = None
        self._router: RunningProc | None = None
        self._router_bin = ""
        self._mock_bin = ""
        self.tokenizer_dir = ""
        self.tokenizer_source = ""

    def prepare(self) -> None:
        self._router_bin = _shared_router_bin(self.case.router_bin)
        _preflight_router_bin(self._router_bin)
        mock = (
            os.environ.get("MOCK_VLLM_RS_BIN", "").strip() or self.case.mock_worker_bin
        )
        self._mock_bin = shutil.which(mock) or str(Path(mock).resolve())
        if not Path(self._mock_bin).is_file():
            raise FileNotFoundError(
                f"mock worker not found: {mock}; run "
                "cargo build --release --example mock_vllm_rs_serve"
            )
        router_source = os.environ.get("VLLM_ROUTER_TOKENIZER", "").strip()
        bench_source = os.environ.get("MODEL_DIR", "").strip()
        self.tokenizer_source = router_source or bench_source or self.model
        self.tokenizer_dir = _tokenizer_directory(self.tokenizer_source)
        if router_source and bench_source:
            if _tokenizer_directory(bench_source) != self.tokenizer_dir:
                raise ValueError(
                    "MODEL_DIR and VLLM_ROUTER_TOKENIZER must select the same tokenizer"
                )
        mode = "on" if self.case.l1_on else "off"
        _progress(
            f"CPU L1 {mode}: tokenizer={self.tokenizer_dir}; no model weights or GPU worker"
        )

    def start(self) -> None:
        if (
            self._worker is not None
            and self._worker.alive()
            and self._router is not None
            and self._router.alive()
        ):
            return
        self._stop_pair()
        self._launch(self.case.l1_on)

    def router_log_text(self) -> str:
        router = self._router
        if router is None:
            return ""
        with router.lock:
            return "".join(router.lines)

    def l1_metrics_text(self) -> str:
        try:
            with urllib.request.urlopen(self.prometheus_url, timeout=5) as resp:
                text = resp.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"L1 metrics unavailable: {exc}") from exc
        return "\n".join(
            line for line in text.splitlines() if line.startswith("vllm_tokenizer_l1_")
        )

    def stop(self) -> None:
        self._stop_pair()

    def _stop_pair(self) -> None:
        if self._router is not None:
            self._router.stop()
            self._router = None
        if self._worker is not None:
            self._worker.stop()
            self._worker = None

    def _timeout(self) -> float:
        return float(os.environ.get("PERF_STACK_TIMEOUT", "60"))

    def _worker_cmd(self) -> tuple[list[str], dict[str, str]]:
        return [
            self._mock_bin,
            "--listen",
            f"{self.case.host}:{self.case.worker_grpc_port}",
            "--served-model-name",
            self.model,
            "--output-tokens",
            str(bench_max_tokens(self.case)),
        ], {"CUDA_VISIBLE_DEVICES": ""}

    def _router_env(self, l1_on: bool) -> dict[str, str]:
        return {
            "VLLM_ROUTER_TOKENIZER": self.tokenizer_dir,
            "VLLM_ROUTER_MODEL": self.model,
            "VLLM_ROUTER_STAGES": "1",
            "VLLM_ROUTER_L0_CACHE": "0",
            "VLLM_ROUTER_L1_CACHE": "1" if l1_on else "0",
        }

    def _router_cmd(self) -> list[str]:
        case = self.case
        return router_cmd(
            self._router_bin,
            host=case.host,
            port=case.router_port,
            worker_urls=f"grpc://{case.host}:{case.worker_grpc_port}",
            worker_startup_timeout_secs=int(self._timeout()),
            worker_startup_check_interval=1,
            prometheus_host=case.host,
            prometheus_port=case.prometheus_port,
        )

    def _launch(self, l1_on: bool) -> None:
        worker_cmd, worker_env = self._worker_cmd()
        worker = launch_worker(
            worker_cmd, label="mock-grpc", env=worker_env, log_prefix="perf"
        )
        try:
            router = launch_router(
                self._router_cmd(),
                router_url=self.router_url,
                env=self._router_env(l1_on),
                timeout=self._timeout(),
                keep_log=True,
                log_prefix="perf",
            )
        except Exception:
            worker.stop()
            raise
        self._worker = worker
        self._router = router
