"""CPU checks for replay input preparation before GPU startup."""

import hashlib
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from unittest.mock import Mock

import pytest

from tests.python.e2e.perf import path
from tests.python.e2e.perf.baseline import BaselineRegression
from tests.python.e2e.perf.router_policy import case_loader, log_summary, stack_launcher
from tests.python.e2e.perf.router_policy import (
    test_router_policy_scenarios as scenarios,
)
from tests.python.e2e.perf.router_policy.data import extract_agentx_ci

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


def test_default_trace_uses_the_case_path(tmp_path, monkeypatch):
    monkeypatch.delenv("TRACELAB_JSONL_URL", raising=False)
    trace = tmp_path / "case-trace.jsonl"
    trace.write_text('{"session": "default"}\n', encoding="utf-8")
    assert case_loader.prepare_trace(trace, out_dir=tmp_path / "run") == trace


def test_missing_default_trace_fails(tmp_path, monkeypatch):
    monkeypatch.delenv("TRACELAB_JSONL_URL", raising=False)
    with pytest.raises(FileNotFoundError, match="TraceLab replay file"):
        case_loader.prepare_trace(tmp_path / "missing.jsonl", out_dir=tmp_path / "run")


def test_trace_override_is_saved_with_the_cell(tmp_path, monkeypatch):
    trace = tmp_path / "case-trace.jsonl"
    trace.write_bytes(b"original trace\n")
    monkeypatch.setenv("TRACELAB_JSONL_URL", "https://example.test/trace.jsonl")
    monkeypatch.setattr(
        case_loader,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(b"downloaded trace\n"),
    )
    result = case_loader.prepare_trace(trace, out_dir=tmp_path / "run")
    assert result == tmp_path / "run" / "trace.jsonl"
    assert result.read_bytes() == b"downloaded trace\n"
    assert trace.read_bytes() == b"original trace\n"


def test_retries_share_a_trace_and_reruns_get_separate_artifacts(tmp_path, monkeypatch):
    clock = Mock()
    clock.now.return_value = datetime(2026, 1, 1, 12, 0, 0, 123456, tzinfo=timezone.utc)
    monkeypatch.setattr(path, "datetime", clock)
    source_case = (
        Path(case_loader.__file__).with_name("cases") / "pd_merge_kv_aware.json"
    )
    config = json.loads(source_case.read_text(encoding="utf-8"))
    config["baseline_metrics"]["jct_s.mean"]["baseline"] = 1
    config["runtime"]["replay_config"] = str(tmp_path / "replay.yml")
    case_file = tmp_path / source_case.name
    case_file.write_text(json.dumps(config), encoding="utf-8")
    work_dir = tmp_path / "run"
    url = "https://example.test/trace.jsonl"
    monkeypatch.setenv("TRACELAB_JSONL_URL", url)
    monkeypatch.delenv("AGENTX_CASE_FILE", raising=False)
    monkeypatch.setenv("AGENTX_RUN_SUFFIX", "test")
    monkeypatch.setattr(case_loader, "PERF_RUN_DIR", work_dir)
    published = tmp_path / "published"
    monkeypatch.setattr(case_loader, "PERF_RESULTS_DIR", published)
    monkeypatch.setattr(case_loader, "_vllm_rs_bin", lambda: "vllm-rs")
    downloads = []
    traces = []
    outputs = []

    def download(source, *, timeout):
        downloads.append(source)
        return io.BytesIO(f"trace download {len(downloads)}\n".encode())

    def measure(run, *, replay_validator, baseline):
        traces.append(run.case.trace_path.read_bytes())
        run.out.mkdir(parents=True, exist_ok=True)
        outputs.append(run.out)
        passed = len(downloads) == 2
        stats = {
            "ok": passed,
            "scenario": run.case.scenario,
            "router_policy": run.case.policy,
            "concurrency": run.case.concurrency,
            "task_num": run.case.task_num,
            "attempt": baseline.number,
            "jct_s": {"mean": 0.5 if passed else 2},
        }
        if getattr(run.case, "result_timestamp", None) is not None:
            stats["timestamp"] = run.case.result_timestamp
        try:
            baseline.check(stats)
        finally:
            (run.out / "calibration.json").write_text(
                json.dumps(stats), encoding="utf-8"
            )
            log_summary._write_results_summary(stats)

    monkeypatch.setattr(case_loader, "urlopen", download)
    monkeypatch.setattr(stack_launcher, "prepare_model", lambda _: tmp_path / "model")
    monkeypatch.setattr(
        stack_launcher,
        "open_cell",
        lambda case, *, out_dir, run_suffix: SimpleNamespace(case=case, out=out_dir),
    )
    monkeypatch.setattr(stack_launcher, "_run_cell", measure)

    with pytest.raises(BaselineRegression, match="Attempt 3/3"):
        scenarios._run_cell(case_file, concurrency=8)
    result_dir = outputs[-1]
    original = {p: p.read_bytes() for p in published.rglob("*.json")}
    assert len(original) == 3

    assert downloads == [url]
    assert traces == [b"trace download 1\n"] * 3
    assert (result_dir.parent / "trace.jsonl").read_bytes() == traces[0]

    rerun_dir = scenarios._run_cell(case_file, concurrency=8)

    assert downloads == [url, url]
    assert rerun_dir.name == "attempt-1"
    assert rerun_dir.parent != result_dir.parent
    assert result_dir.parent.parent.name == "c8-pd_merge_kv_aware-test"
    assert (
        rerun_dir.parent.parent.name
        == "c8-pd_merge_kv_aware-test-20260101_120000_123456"
    )
    assert {out.parent for out in outputs[:3]} == {result_dir.parent}
    assert list(rerun_dir.parent.glob("attempt-*")) == [rerun_dir]
    assert all(p.read_bytes() == data for p, data in original.items())
    reports = list(published.rglob("*.json"))
    assert len(reports) == 4
    first = [json.loads(p.read_text(encoding="utf-8")) for p in original]
    second_path = next(p for p in reports if p not in original)
    second = json.loads(second_path.read_text(encoding="utf-8"))
    assert {p.parent.name for p in original} == {
        f"{config['id']}_{first[0]['timestamp']}"
    }
    assert second_path.parent.name == f"{config['id']}_{second['timestamp']}"
    assert all(p.parent.parent == published for p in reports)
    assert not list(published.rglob("execution-*"))
    assert all(s["ok"] is False for s in first)
    assert second["ok"] is True and second["attempt"] == 1
    assert {s["timestamp"] for s in first} == {first[0]["timestamp"]}
    assert first[0]["timestamp"] == "20260101_120000_123456"
    assert second["timestamp"] == "20260101_120000_123457"
    assert second["timestamp"] > first[0]["timestamp"]

    def selection_key(path):
        retry = int(path.stem.rsplit("-retry-", 1)[1]) if "-retry-" in path.stem else 0
        return path.parent.name, retry

    # Consumer contract: newest timestamp first, then largest retry number.
    assert max(original, key=selection_key).stem.endswith("-retry-2")
    assert max(reports, key=selection_key) == second_path


@pytest.mark.parametrize("suffix", [None, "matrix"])
def test_ungated_cells_reserve_independent_run_directories(
    tmp_path, monkeypatch, suffix
):
    clock = Mock()
    clock.now.return_value = datetime(2026, 1, 1, 12, 0, 0, 123456, tzinfo=timezone.utc)
    monkeypatch.setattr(path, "datetime", clock)
    monkeypatch.setattr(case_loader, "PERF_RUN_DIR", tmp_path / "run")
    monkeypatch.setattr(case_loader, "PERF_RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(case_loader, "_vllm_rs_bin", lambda: "vllm-rs")
    monkeypatch.setattr(
        case_loader, "packaged_replay_agentx_yaml", lambda _: tmp_path / "replay.yaml"
    )
    monkeypatch.setattr(stack_launcher, "prepare_model", lambda _: tmp_path / "model")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.delenv("AGENTX_CASE_FILE", raising=False)
    if suffix is None:
        monkeypatch.delenv(case_loader.RUN_SUFFIX_ENV, raising=False)
    else:
        monkeypatch.setenv(case_loader.RUN_SUFFIX_ENV, suffix)
    monkeypatch.setenv("TRACELAB_JSONL_URL", "https://example.test/trace.jsonl")
    traces = iter([b"first", b"second"])
    monkeypatch.setattr(
        case_loader, "urlopen", lambda *a, **kw: io.BytesIO(next(traces))
    )
    case_file = (
        Path(case_loader.__file__).with_name("cases") / "pd_merge_cache_aware.json"
    )
    runs = []

    def measure(run, *, replay_validator, baseline):
        run.clients.close()
        assert not baseline.metrics
        runs.append(run)
        stats = dict(
            ok=True,
            scenario=run.case.scenario,
            router_policy=run.case.policy,
            concurrency=run.case.concurrency,
            task_num=run.case.task_num,
            timestamp=run.case.result_timestamp,
            sample=len(runs),
        )
        (run.out / "calibration.json").write_text(json.dumps(stats), encoding="utf-8")

    monkeypatch.setattr(stack_launcher, "_run_cell", measure)
    first = scenarios._run_cell(case_file, concurrency=8)
    second = scenarios._run_cell(case_file, concurrency=8)
    # Both calibrations must survive until the first execution publishes.
    for directory in (second, first):
        stats = json.loads((directory / "calibration.json").read_text(encoding="utf-8"))
        log_summary._write_results_summary(stats)
    reports = sorted((tmp_path / "results").rglob("*.json"))
    assert [json.loads(p.read_text(encoding="utf-8"))["sample"] for p in reports] == [
        1,
        2,
    ]
    assert [r.case.trace_path.read_bytes() for r in runs] == [b"first", b"second"]
    assert first.parent == second.parent == tmp_path / "run"
    prefix = "c8-pd_merge_cache_aware-"
    assert first.name == prefix + (suffix or "20260101_120000_123456")
    assert second.name == prefix + (
        "matrix-20260101_120000_123456" if suffix else "20260101_120000_123457"
    )
    assert os.environ.get(case_loader.RUN_SUFFIX_ENV) == suffix
    assert "AGENTX_CASE_FILE" not in os.environ
    for run in runs:
        assert run.env[case_loader.RUN_SUFFIX_ENV] == run.out.name.removeprefix(prefix)
        assert run.env["AGENTX_CASE_FILE"] == str(case_file.resolve())


def test_pinned_agentx_rejects_serial_fork_replay(tmp_path, monkeypatch):
    source_case = (
        Path(case_loader.__file__).with_name("cases") / "pd_disagg_kv_aware.json"
    )
    config = json.loads(source_case.read_text(encoding="utf-8"))
    config["benchmark_params"]["max_inflight"] = 1
    config["runtime"]["replay_config"] = str(tmp_path / "replay.yml")
    case_file = tmp_path / source_case.name
    case_file.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.delenv("AGENTX_CASE_FILE", raising=False)
    monkeypatch.setattr(case_loader, "_vllm_rs_bin", lambda: "vllm-rs")
    monkeypatch.setattr(
        scenarios,
        "prepare_trace",
        lambda *args, **kwargs: pytest.fail("invalid replay reached trace preparation"),
    )

    with pytest.raises(ValueError, match="max_inflight=2"):
        scenarios._run_cell(case_file, concurrency=8)


def test_failed_download_preserves_the_previous_trace(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACELAB_JSONL_URL", "https://example.test/trace.jsonl")
    out = tmp_path / "run"
    out.mkdir()
    previous = out / "trace.jsonl"
    previous.write_bytes(b"previous trace\n")

    class InterruptedDownload(io.BytesIO):
        def read(self, size=-1):
            if self.tell():
                raise OSError("download interrupted")
            return super().read(3)

    monkeypatch.setattr(
        case_loader, "urlopen", lambda *args, **kwargs: InterruptedDownload(b"partial")
    )
    with pytest.raises(OSError, match="download interrupted"):
        case_loader.prepare_trace(tmp_path / "default.jsonl", out_dir=out)
    assert previous.read_bytes() == b"previous trace\n"
    assert list(out.iterdir()) == [previous]


def test_http_error_fails_trace_preparation(tmp_path, monkeypatch):
    url = "https://example.test/missing.jsonl"
    monkeypatch.setenv("TRACELAB_JSONL_URL", url)

    def missing(*args, **kwargs):
        raise HTTPError(url, 404, "Not found", None, None)

    monkeypatch.setattr(case_loader, "urlopen", missing)
    out = tmp_path / "run"
    with pytest.raises(HTTPError, match="404"):
        case_loader.prepare_trace(tmp_path / "default.jsonl", out_dir=out)
    assert not list(out.iterdir())


@pytest.mark.parametrize("trace_type", ["agentX", "tracelab"])
def test_pinned_trace_ignores_tracelab_override(tmp_path, monkeypatch, trace_type):
    trace = tmp_path / "pinned.jsonl"
    trace.write_bytes(b"pinned replay data\n")
    expected = hashlib.sha256(trace.read_bytes()).hexdigest()
    monkeypatch.setenv("TRACELAB_JSONL_URL", "https://example.test/tracelab.jsonl")

    def unexpected_download(*args, **kwargs):
        pytest.fail("pinned traces must not use the TraceLab URL override")

    monkeypatch.setattr(case_loader, "urlopen", unexpected_download)
    assert (
        case_loader.prepare_trace(
            trace,
            out_dir=tmp_path / "run",
            trace_type=trace_type,
            expected_sha256=expected,
        )
        == trace
    )


@pytest.mark.parametrize("expected", ["", "0" * 64], ids=["missing_hash", "wrong_hash"])
def test_agentx_trace_requires_a_matching_hash(tmp_path, expected):
    trace = tmp_path / "agentx.jsonl"
    trace.write_bytes(b"changed AgentX data\n")
    with pytest.raises(ValueError, match="trace_sha256|SHA256 mismatch"):
        case_loader.prepare_trace(
            trace,
            out_dir=tmp_path / "run",
            trace_type="agentX",
            expected_sha256=expected,
        )
    assert not (tmp_path / "run").exists()


def test_pinned_tracelab_rejects_changed_data(tmp_path, monkeypatch):
    monkeypatch.delenv("TRACELAB_JSONL_URL", raising=False)
    trace = tmp_path / "pinned.jsonl"
    trace.write_bytes(b"changed replay data\n")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        case_loader.prepare_trace(
            trace,
            out_dir=tmp_path / "run",
            expected_sha256="0" * 64,
        )
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("trace_type", ["agentX", "tracelab"])
@pytest.mark.parametrize("tampered", [False, True])
def test_pinned_trace_accepts_crlf_but_rejects_content_changes(
    tmp_path, trace_type, tampered, monkeypatch
):
    monkeypatch.delenv("TRACELAB_JSONL_URL", raising=False)
    original = b'{"session": "first"}\n{"session": "second"}\n'
    expected = hashlib.sha256(original).hexdigest()
    body = original.replace(b"\n", b"\r\n")
    if tampered:
        body = body.replace(b"first", b"changed")
    trace = tmp_path / "trace.jsonl"
    trace.write_bytes(body)
    if tampered:
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            case_loader.prepare_trace(
                trace,
                out_dir=tmp_path / "run",
                trace_type=trace_type,
                expected_sha256=expected,
            )
    else:
        assert (
            case_loader.prepare_trace(
                trace,
                out_dir=tmp_path / "run",
                trace_type=trace_type,
                expected_sha256=expected,
            )
            == trace
        )
    assert trace.read_bytes() == body


def test_pd_agentx_fits_all_pd_cases():
    suite = Path(__file__).parents[1] / "e2e/perf/router_policy"
    trace = suite / "data" / extract_agentx_ci.TRACE_FILE
    body = trace.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(body).hexdigest() == extract_agentx_ci.TRACE_SHA256
    sessions = [json.loads(line) for line in body.splitlines()]
    assert len(sessions) == 16
    assert [session["id"] for session in sessions] == list(extract_agentx_ci.WINDOWS)
    requests_per_session = []
    requests = []
    for session in sessions:
        assert session["hash_id_scope"] == "local"
        session_requests = [
            request
            for group in session["requests"]
            for request in (
                group["requests"] if group.get("type") == "subagent" else [group]
            )
        ]
        requests_per_session.append(len(session_requests))
        for request in session_requests:
            assert request.get("type") != "subagent"
            assert request["in"] > 0 and request["out"] > 1
            assert (
                len(request["hash_ids"])
                == (request["in"] + session["block_size"] - 1) // session["block_size"]
            )
        requests.extend(session_requests)
    assert sorted(requests_per_session) == [2] * 14 + [3] * 2
    assert len(requests) == 34
    assert sum(request["in"] for request in requests) == 402624
    assert sum(request["out"] for request in requests) == 19148
    longest = max(request["in"] + request["out"] for request in requests)
    assert longest == 62714
    for policy in ("cache_aware", "kv_aware"):
        case = case_loader.load_case(suite / "cases" / f"pd_disagg_{policy}.json")
        assert suite.parents[4] / case["runtime"]["trace_path"] == trace
        assert case["runtime"]["trace_type"] == "agentX"
        assert case["runtime"]["trace_sha256"] == extract_agentx_ci.TRACE_SHA256
        assert case["runtime"]["endpoint"] == "/v1/completions"
        assert case["runtime"]["sample_seed"] == 4773
        assert case["benchmark_params"]["task-num"] == 16
        assert case["benchmark_params"]["max-concurrency"] == [8]
        assert case["benchmark_params"]["max_inflight"] == 2
        assert case["benchmark_params"]["task_waves"] is True
        assert case["workers"]["count"] == 4
        assert case["workers"]["prefill_count"] == 2
        worker = case["workers"]["per_worker"]
        assert longest <= worker["max_model_len"] == 65536
        assert worker["kv_cache_memory_bytes"] == 12 * 1024**3
