"""Python-owned #513 scenarios through real HTTP requests and KV events."""

from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
import requests

from tests.python.e2e.helpers.kv_runtime import ResponseGate, Scenario, wait_for
from tests.python.e2e.reliability.request_pause import RequestPause


pytestmark = [pytest.mark.cpu]

POLICY = "vllm_router_rs::policies::kv_aware::"


@pytest.fixture
def credit_case(acc_case):
    acc_case.stop_b_monitor()
    return acc_case


def assert_worker_idle(case):
    def released():
        with requests.Session() as session:
            session.trust_env = False
            response = session.get(f"{case.url}/workers", timeout=5)
            response.raise_for_status()
            workers = response.json()["workers"]
        assert len(workers) == len(case.workers), workers
        return all(worker["load"] == 0 for worker in workers)

    wait_for(released, "all Router worker request reservations released")


@pytest.fixture
def pd_credit_case(tmp_path):
    case = Scenario(tmp_path)
    try:
        case.start_workers(count=4)
        case.start_router(worker_indices=(0, 1, 2, 3), pd=True)
        yield case
    finally:
        case.close()


@pytest.mark.parametrize("stage", ["prefill", "decode"])
@pytest.mark.parametrize("fault", ["clear", "gap"])
@pytest.mark.requires_gdb
def test_pd_reprices_revoked_candidate_and_releases_ledger(
    pd_credit_case, stage, fault
):
    case = pd_credit_case
    prompt = case.new_prompt()
    for index, length in enumerate((33, 17, 33, 17)):
        case.prime(index, prompt[:length])
    affected = 0 if stage == "prefill" else 2
    selected = affected + 1
    tag = uuid4().hex
    gate = ResponseGate()
    case.gateways[selected].gates[tag] = gate
    metric = f"vllm_router_pd_active_{stage}_tokens"
    with RequestPause(
        case.router.proc.pid, case.directory / "request-pause.log"
    ) as pause:
        pause.arm(POLICY + "PdWorkPrices::validate", ignore=int(stage == "decode"))
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(case.completion, prompt, tag=tag)
            try:
                pause.wait()
                if fault == "clear":
                    case.wait_sequence(affected, case.clear_worker(affected))
                else:
                    case.gap(index=affected, count=1)
                pause.resume()
                assert gate.entered.wait(15), (
                    "Repriced healthy candidate did not receive request"
                )
                assert case.metric(metric, worker=case.gateways[selected].url) == (
                    17 if stage == "prefill" else 33
                )
                assert case.metric(metric, worker=case.gateways[affected].url) == 0
            finally:
                if pause.breakpoint is not None:
                    pause.resume()
                gate.release.set()
            result = pending.result(timeout=15)
    assert result["worker"] == (1 if stage == "prefill" else 0)
    assert result["decode_worker"] == (3 if stage == "decode" else 2)
    wait_for(
        lambda: (
            case.metric("vllm_router_pd_active_prefill_tokens") == 0
            and case.metric("vllm_router_pd_active_decode_tokens") == 0
            and case.metric("vllm_router_pd_pending_decode_tokens") == 0
        ),
        "all P/D token reservations released",
    )


@pytest.mark.parametrize("fault", ["clear", "gap"])
@pytest.mark.requires_gdb
def test_revocation_between_lookup_and_reservation(credit_case, fault):
    case = credit_case
    prompt = case.a_prompts[0]
    with case.hold_b_receipt():
        with RequestPause(
            case.router.proc.pid, case.directory / "request-pause.log"
        ) as pause:
            pause.arm(POLICY + "SelectionPlan::discard_revoked_credit")
            before = len(case.lines())
            with ThreadPoolExecutor(max_workers=1) as executor:
                pending = executor.submit(case.completion, prompt)
                try:
                    pause.wait()
                    if fault == "clear":
                        sequence = case.clear_worker(0)
                        case.wait_sequence(0, sequence)
                    else:
                        case.gap()
                finally:
                    pause.resume()
                result = pending.result(timeout=15)
    assert result["worker"] == 0
    assert result["usage"]["prompt_tokens_details"]["cached_tokens"] == (
        0 if fault == "clear" else 32
    )
    assert case.decision(0, after=before) == 33
    assert (
        case.metric("vllm_router_kv_placement_lookups_total", result="credit_revoked")
        >= 1
    )
    case.check_b()
    assert_worker_idle(case)
    if fault == "gap":
        case.recover()
    else:
        case.wait_sequence(0, case.a.last_sequence())
    case.assert_a_credit(True, tokens=prompt, actual_cached=32)


@pytest.mark.requires_gdb
def test_healthy_peer_wins_after_selected_cache_clears(credit_case):
    case = credit_case
    prompt = case.a_prompts[0]
    case.prime(1, prompt)
    before = len(case.lines())
    with RequestPause(
        case.router.proc.pid, case.directory / "request-pause.log"
    ) as pause:
        pause.arm(POLICY + "SelectionPlan::discard_revoked_credit")
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(case.completion, prompt)
            try:
                pause.wait()
                case.wait_sequence(0, case.clear_worker(0))
            finally:
                pause.resume()
            result = pending.result(timeout=15)
    assert result["worker"] == 1
    assert result["usage"]["prompt_tokens_details"]["cached_tokens"] == 32
    assert case.decision(1, after=before) == 1
    assert_worker_idle(case)


@pytest.mark.requires_gdb
def test_batch_reprices_every_cleared_prompt(credit_case):
    case = credit_case
    prompts = case.a_prompts[:2]
    before = len(case.lines())
    with case.hold_b_receipt():
        with RequestPause(
            case.router.proc.pid, case.directory / "request-pause.log"
        ) as pause:
            pause.arm(POLICY + "SelectionPlan::discard_revoked_credit")
            with ThreadPoolExecutor(max_workers=1) as executor:
                pending = executor.submit(case.completion, prompts)
                try:
                    pause.wait()
                    case.wait_sequence(0, case.clear_worker(0))
                finally:
                    pause.resume()
                result = pending.result(timeout=15)
    assert result["worker"] == 0
    assert result["input_tokens"] == 66
    assert result["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    assert case.decision(0, after=before, input_tokens=66) == 66
    assert_worker_idle(case)


@pytest.mark.ready
def test_batch_keeps_each_prompts_own_cache_credit(credit_case):
    case = credit_case
    prompts = [case.a_prompts[0], case.new_prompt()]
    with case.hold_b_receipt():
        before = len(case.lines())
        result = case.completion(prompts)
    assert result["worker"] == 0
    assert result["usage"]["prompt_tokens_details"]["cached_tokens"] == 32
    assert case.decision(0, after=before, input_tokens=66) == 34
    assert_worker_idle(case)


@pytest.mark.parametrize(
    "revocations", [1, 3], ids=["retry_current_proof", "bounded_fallback"]
)
@pytest.mark.requires_gdb
def test_commit_retries_use_current_evidence(credit_case, revocations):
    case = credit_case
    prompt = case.a_prompts[0]
    with case.hold_b_receipt():
        with RequestPause(
            case.router.proc.pid, case.directory / "request-pause.log"
        ) as pause:
            pause.arm(POLICY + "pin_credit")
            before = len(case.lines())
            with ThreadPoolExecutor(max_workers=1) as executor:
                pending = executor.submit(case.completion, prompt)
                try:
                    for index in range(revocations):
                        pause.wait()
                        case.wait_sequence(0, case.clear_worker(0))
                        case.prime(0, prompt)
                        pause.resume(keep_breakpoint=index + 1 < revocations)
                finally:
                    if pause.breakpoint is not None:
                        pause.resume()
                result = pending.result(timeout=15)
    assert result["worker"] == 0
    assert result["usage"]["prompt_tokens_details"]["cached_tokens"] == 32
    assert case.decision(0, after=before) == (1 if revocations == 1 else 33)
    assert (
        case.metric(
            "vllm_router_kv_placement_lookups_total", result="credit_pin_revoked"
        )
        == revocations
    )
    assert_worker_idle(case)


@pytest.mark.requires_gdb
def test_disconnect_between_credit_pin_and_commit(credit_case):
    case = credit_case
    prompt = case.a_prompts[0]
    revoked = case.metric(
        "vllm_router_kv_placement_lookups_total", result="credit_pin_revoked"
    )
    with case.hold_b_receipt():
        with RequestPause(
            case.router.proc.pid, case.directory / "request-pause.log"
        ) as pause:
            pause.arm(POLICY + "pin_credit")
            before = len(case.lines())
            with ThreadPoolExecutor(max_workers=1) as executor:
                pending = executor.submit(case.completion, prompt)
                try:
                    pause.wait()
                    resets = case.recovery_count("incarnation_reset")
                    case.a.disconnect_live()
                    case.wait_recovery("incarnation_reset", resets)
                finally:
                    pause.resume()
                result = pending.result(timeout=15)
    assert result["worker"] == 0
    assert result["usage"]["prompt_tokens_details"]["cached_tokens"] == 32
    assert case.decision(0, after=before) == 33
    assert (
        case.metric(
            "vllm_router_kv_placement_lookups_total", result="credit_pin_revoked"
        )
        > revoked
    )
    assert_worker_idle(case)
    case.a.reconnect_live()
    case.recover()
    case.assert_a_credit(True, tokens=prompt, actual_cached=32)
