"""CPU checks for replay input preparation before GPU startup."""

import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from tests.python.e2e.perf.router_policy import case_loader, stack_launcher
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
    monkeypatch.setattr(case_loader, "_vllm_rs_bin", lambda: "vllm-rs")
    downloads = []
    traces = []

    def download(source, *, timeout):
        downloads.append(source)
        return io.BytesIO(f"trace download {len(downloads)}\n".encode())

    def measure(run, *, replay_validator, baseline):
        traces.append(run.case.trace_path.read_bytes())
        run.out.mkdir(parents=True, exist_ok=True)
        (run.out / "calibration.json").write_bytes(traces[-1])
        passed = baseline.number == 3 or len(downloads) == 2
        baseline.check({"jct_s": {"mean": 0.5 if passed else 2}})

    monkeypatch.setattr(case_loader, "urlopen", download)
    monkeypatch.setattr(stack_launcher, "prepare_model", lambda _: tmp_path / "model")
    monkeypatch.setattr(
        stack_launcher,
        "open_cell",
        lambda case, *, out_dir: SimpleNamespace(case=case, out=out_dir),
    )
    monkeypatch.setattr(stack_launcher, "_run_cell", measure)

    result_dir = scenarios._run_cell(case_file, concurrency=8)

    assert downloads == [url]
    assert traces == [b"trace download 1\n"] * 3
    assert (result_dir.parent / "trace.jsonl").read_bytes() == traces[0]

    rerun_dir = scenarios._run_cell(case_file, concurrency=8)

    assert downloads == [url, url]
    assert rerun_dir.name == "attempt-1"
    assert rerun_dir.parent != result_dir.parent
    assert list(rerun_dir.parent.glob("attempt-*")) == [rerun_dir]
    assert (
        result_dir.parent / "attempt-2" / "calibration.json"
    ).read_bytes() == traces[0]
    assert (rerun_dir / "calibration.json").read_bytes() == b"trace download 2\n"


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


def test_bypass_trace_fits_one_l4_wave():
    suite = Path(case_loader.__file__).parent
    case = case_loader.load_case(suite / "cases/pd_disagg_kv_aware_bypass.json")
    trace = suite.parents[4] / case["runtime"]["trace_path"]
    assert trace.name == "agentx-l4-pd-bypass-c8.jsonl"
    data = trace.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == case["runtime"]["trace_sha256"]
    sessions = [json.loads(line) for line in data.splitlines()]
    bench = case["benchmark_params"]
    assert bench["task-num"] == len({s["id"] for s in sessions}) == 8
    assert bench["max-concurrency"] == [8]
    assert bench["task_waves"] is True
    assert [len(s["requests"]) for s in sessions] == [1, 7, 1, 4, 5, 12, 7, 1]
    requests = [r for s in sessions for r in s["requests"]]
    assert len(requests) == 38
    assert sum(r["in"] for r in requests) == 1595072
    assert sum(r["out"] for r in requests) == 11226
    budget = case["workers"]["per_worker"]["max_model_len"]
    assert max(r["in"] + r["out"] for r in requests) <= budget == 65536
