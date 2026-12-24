"""The CPU L1 launcher must align tokenizer assets before starting processes."""

import urllib.error
import sys
from types import SimpleNamespace

import pytest

from tests.python.e2e.perf.l1_encode.case_loader import load_cases
from tests.python.e2e.perf.l1_encode import stack_launcher as launcher

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


def _snapshot(path):
    path.mkdir()
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (path / name).write_text("{}", encoding="utf-8")
    return path


@pytest.mark.parametrize("same", [True, False], ids=["file-and-directory", "mismatch"])
def test_l1_rejects_mismatched_router_and_bench_tokenizers(tmp_path, monkeypatch, same):
    router = _snapshot(tmp_path / "router-tokenizer")
    bench = router if same else _snapshot(tmp_path / "bench-tokenizer")
    mock = tmp_path / "mock"
    mock.touch()
    monkeypatch.setenv("VLLM_ROUTER_TOKENIZER", str(router / "tokenizer.json"))
    monkeypatch.setenv("MODEL_DIR", str(bench))
    monkeypatch.setenv("MOCK_VLLM_RS_BIN", str(mock))
    monkeypatch.setattr(launcher, "_shared_router_bin", lambda _: str(mock))
    monkeypatch.setattr(launcher, "_preflight_router_bin", lambda _: None)
    case = load_cases()[0]
    stack = launcher.L1Stack(case, case.model)
    if same:
        stack.prepare()
        assert stack._router_env(True)["VLLM_ROUTER_TOKENIZER"] == str(bench.resolve())
        assert stack._worker_cmd()[1]["CUDA_VISIBLE_DEVICES"] == ""
    else:
        with pytest.raises(ValueError, match="same tokenizer"):
            stack.prepare()
    assert stack._worker is None and stack._router is None


def test_l1_downloads_only_tokenizer_assets(tmp_path, monkeypatch):
    snapshot = _snapshot(tmp_path / "snapshot")
    observed = {}

    def download(source, **kwargs):
        observed.update(source=source, **kwargs)
        return str(snapshot)

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download)
    )
    assert launcher._tokenizer_directory("test/model") == str(snapshot.resolve())
    assert observed["source"] == "test/model"
    assert "tokenizer.json" in observed["allow_patterns"]
    assert all(
        "safetensors" not in pattern and ".bin" not in pattern
        for pattern in observed["allow_patterns"]
    )


def test_l1_metric_fetch_failure_cannot_pass_bypass_check(monkeypatch):
    def unavailable(*args, **kwargs):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(launcher.urllib.request, "urlopen", unavailable)
    case = load_cases()[0]
    with pytest.raises(RuntimeError, match="L1 metrics unavailable"):
        launcher.L1Stack(case, case.model).l1_metrics_text()
