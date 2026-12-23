"""CPU coverage for the Program scheduling replay's publication checks."""

import json
from types import SimpleNamespace

import pytest

from tests.python.e2e.perf.router_policy import case_loader, log_summary

pytestmark = [pytest.mark.ready, pytest.mark.cpu]

DISPATCH = "vllm_router_agent_aware_queue_wait_seconds_count"
TTL = "vllm_router_agent_aware_armed_ttl_seconds_sum"


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(case_loader, "PERF_RESULTS_DIR", tmp_path / "published")
    case = SimpleNamespace(
        program_arm="program_scheduling",
        policy="cache_aware",
        scenario="program",
        worker_count=4,
        prefill_count=2,
        concurrency=2,
        task_num=2,
    )
    row = dict(
        status="success",
        ttft_seconds=0.1,
        latency_seconds=0.5,
        output_tokens=3,
        started_at="2026-01-01T00:00:00Z",
        finished_at="2026-01-01T00:00:00.500Z",
    )
    (tmp_path / "requests.jsonl").write_text((json.dumps(row) + "\n") * 2)
    durations = dict(n=2, mean=1, p50=1, p95=1, p99=1)
    (tmp_path / "summary.json").write_text(
        json.dumps({"tasks": {"duration_seconds": durations}})
    )
    for phase in ("before", "after"):
        path = tmp_path / phase
        path.mkdir()
        for i in range(4):
            prompt = (i + 1) * 100 if phase == "after" else 0
            cached = 50 if phase == "after" else 0
            transfer = i if phase == "after" else 0
            (path / f"engine{i}.prom").write_text(
                f"vllm:prompt_tokens_total {20 + prompt}\n"
                f"vllm:prompt_tokens_cached_total {10 + cached}\n"
                'vllm:prompt_tokens_by_source_total{source="local_compute"} 500\n'
                'vllm:prompt_tokens_by_source_total{source="external_kv_transfer",engine="0"} '
                f"{100 + transfer}\n"
            )
    (tmp_path / "after/router.prom").write_text(
        f'{DISPATCH}{{target="a"}} 1\n{DISPATCH}{{target="b"}} 1\n'
        f'{TTL}{{target="a",source="request_hint"}} 0.5\n'
    )
    return SimpleNamespace(case=case, out=tmp_path)


def calibrate(run):
    log_summary.write_calibration(
        run,
        replay_validator=lambda *args, **kwargs: {"errors": []},
        result_dir=run.out,
        replay_rc=0,
        wall_seconds=1,
        stalled=False,
    )
    return json.loads((run.out / "calibration.json").read_text())


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("prefill_count", [0, 2])
def test_program_pair_counts_only_prefill_prompt_tokens(run, enabled, prefill_count):
    run.case.prefill_count = prefill_count
    if not enabled:
        run.case.program_arm = "cache_aware"
        (run.out / "after/router.prom").write_text("# No Program observations\n")
    stats = calibrate(run)
    assert stats["ok"]
    assert not list((run.out / "published").rglob("*.json"))
    assert stats["arm"] == run.case.program_arm
    assert stats["makespan_seconds"] == 0.5
    assert stats["failed"] == stats["timeouts"] == 0
    checks = stats["router_policy_checks"]
    assert checks["program_dispatches"] == (2 if enabled else 0)
    assert checks["armed_ttl_seconds_sum"] == (0.5 if enabled else 0)
    prefill = stats["prefill"]
    assert prefill["prompt_tokens"] == (300 if prefill_count else 1000)
    assert prefill["prompt_tokens_cached"] == (100 if prefill_count else 200)
    assert prefill["prompt_token_hit_rate"] == (1 / 3 if prefill_count else 0.2)
    if prefill_count:
        assert checks["external_kv_transfer_tokens"] == 5
    else:
        assert "external_kv_transfer_tokens" not in checks


def test_program_pair_rejects_incomplete_window_and_reports_timeouts(run):
    path = run.out / "requests.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0].pop("finished_at")
    rows.append({"status": "error", "error": "ReadTimeout: timed out"})
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(SystemExit):
        calibrate(run)
    stats = json.loads((run.out / "calibration.json").read_text())
    assert stats["makespan_seconds"] is None
    assert stats["failed"] == stats["timeouts"] == 1
    assert stats["success"] == 2
    assert any("makespan" in msg for msg in stats["router_policy_checks"]["errors"])


@pytest.mark.parametrize(
    "enabled,path,contents,error",
    [
        (False, "router", f"{DISPATCH} 1\n", "expected 0 Program dispatches"),
        (True, "router", f"{DISPATCH} 1\n{TTL} 1\n", "expected 2 Program dispatches"),
        (True, "router", f"{DISPATCH} 2\n{TTL} 0\n", "positive retention TTL"),
        (True, "router", f"{DISPATCH} 2\n{TTL} NaN\n", "positive retention TTL"),
        (True, "engine0", "vllm:prompt_tokens_total 0\n", "Prefill prompt token"),
        (True, "engine2", "vllm:prompt_tokens_total 500\n", "external_kv_transfer"),
    ],
)
def test_invalid_program_evidence_blocks_publication(
    run, enabled, path, contents, error
):
    if not enabled:
        run.case.program_arm = "cache_aware"
    (run.out / "after" / f"{path}.prom").write_text(contents)
    with pytest.raises(SystemExit, match="1"):
        calibrate(run)
    stats = json.loads((run.out / "calibration.json").read_text())
    assert any(error in reason for reason in stats["router_policy_checks"]["errors"])
    assert not list((run.out / "published").rglob("*.json"))


@pytest.mark.parametrize("value", ["100", "99", "NaN", "1e308"])
def test_decode_transfer_must_increase_during_baseline(run, value):
    run.case.program_arm = "cache_aware"
    (run.out / "after/router.prom").write_text("# No Program observations\n")
    for i in (2, 3):
        (run.out / "after" / f"engine{i}.prom").write_text(
            'vllm:prompt_tokens_by_source_total{source="external_kv_transfer"} '
            f"{value}\n"
            'vllm:prompt_tokens_by_source_total{source="local_cache_hit"} 1000\n'
        )
    with pytest.raises(SystemExit, match="1"):
        calibrate(run)
    stats = json.loads((run.out / "calibration.json").read_text())
    checks = stats["router_policy_checks"]
    assert len(checks["errors"]) == 1
    assert "external_kv_transfer" in checks["errors"][0]
    assert checks["external_kv_transfer_tokens"] == (0 if value == "100" else None)
