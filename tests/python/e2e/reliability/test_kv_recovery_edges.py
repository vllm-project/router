"""Idle catch-up, multiple-source faults and live/replay handoff boundaries."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
import requests

from tests.python.e2e.helpers.kv_events import empty_batch
from tests.python.e2e.helpers.kv_runtime import ResponseGate, Scenario, wait_for
from tests.python.e2e.reliability.request_pause import RequestPause


pytestmark = [pytest.mark.cpu]


@pytest.mark.ready
def test_idle_catchup_discovers_a_store_without_a_live_gap(acc_case):
    case = acc_case
    case.pause_a()
    before = case.a.request_count()
    first = case.a.last_sequence() + 1
    prompt = case.new_prompt()
    stored = case.prime(0, prompt, applied=False)
    request = case.a.request(first, after=before)
    # No newer live message was sent: the periodic reconciliation found this Store.
    case.assert_a_credit(False, tokens=prompt, actual_cached=32)
    idle_catchup = case.recovery_count("idle_catchup")
    case.a.reply(request)
    case.wait_sequence(0, stored)
    case.wait_recovery("idle_catchup", idle_catchup)
    case.a.resume()
    case.assert_a_credit(True, tokens=prompt, actual_cached=32)
    case.check_b()


@pytest.mark.ready
def test_idle_timer_alone_keeps_verified_credit(acc_case):
    case = acc_case
    case.pause_a()
    before = case.a.request_count()
    next_sequence = case.a.last_sequence() + 1
    request = case.a.request(next_sequence, after=before)
    # Hold an idle replay open. An unanswered timer probe is not proof of loss.
    case.assert_a_credit(True, actual_cached=32)
    case.check_b()
    case.a.reply(request, [])
    case.a.resume()
    case.assert_a_credit(True, actual_cached=32)


@pytest.mark.parametrize("affected", [(1,), (0, 1)], ids=["fault_on_b", "both_sources"])
@pytest.mark.ready
def test_faults_are_scoped_to_each_source(acc_case, affected):
    case = acc_case
    case.stop_b_monitor()
    prompt = case.new_prompt()
    for index in (0, 1):
        case.prime(index, prompt)
    before = case.recovery_count("sequence_gap")
    for index in affected:
        case.gap(index=index, count=1)
    wait_for(
        lambda: case.recovery_count("sequence_gap") >= before + len(affected),
        "each affected source reports its own sequence gap",
    )
    # Both workers have the same real cache. Inspect whichever candidate is chosen.
    for _ in range(3):
        after = len(case.lines())
        result = case.completion(prompt)
        expected = 33 if result["worker"] in affected else 1
        assert case.decision(result["worker"], after=after) == expected
        assert result["usage"]["prompt_tokens_details"]["cached_tokens"] == 32
        if affected == (1,):
            assert result["worker"] == 0, "Healthy A must retain its cache advantage"
    # Restore each source independently and force one probe to each via active load.
    for index in affected:
        proxy = case.proxies[index]
        after = len(case.lines())
        target = proxy.last_sequence()
        proxy.resume()
        case.wait_sequence(index, target, after=after)
        probe = case.new_prompt()
        case.prime(index, probe)
        after = len(case.lines())
        result = case.completion(probe)
        assert result["worker"] == index
        assert case.decision(index, after=after) == 1
    assert case.router.proc.poll() is None


@pytest.mark.requires_gdb
def test_live_clear_is_applied_once_during_replay(acc_case):
    case = acc_case
    case.stop_b_monitor()
    with RequestPause(
        case.router.proc.pid, case.directory / "handoff-pause.log"
    ) as pause:
        _, _, request = case.gap()
        clear = case.clear_worker(0)
        fresh = case.new_prompt()
        case.prime(0, fresh, applied=False)
        barrier = case.recovery_count("clear_barrier")
        after_log = len(case.lines())
        # B's producer is quiet. The third push is an empty live marker, so
        # reaching it proves A's two preceding Clears entered Router's buffer.
        pause.arm(
            "vllm_router_rs::kv_index::source::events::live_event_buffer::"
            "LiveEventBuffer::push",
            ignore=2,
        )
        try:
            case.a.emit(clear, copies=2)
            marker = case.a.append_empty()[0]
            pause.wait()
            history = case.a.snapshot()
            case.a.reply(
                request,
                [(seq, history[seq]) for seq in range(clear, marker + 1)],
                eof=False,
            )
            case.observations.append(
                {"clear_queued_before_eof": clear, "copies": 2, "live_marker": marker}
            )
        finally:
            pause.resume()
        case.a.reply(request, [], eof=True)
        case.wait_sequence(0, marker, after=after_log, channel="replay")
    case.a.resume()
    case.assert_a_credit(True, tokens=fresh, actual_cached=32)
    assert case.recovery_count("clear_barrier") == barrier + 1
    case.check_b()


@pytest.mark.parametrize("acc_case", [True], indirect=True, ids=["strict"])
@pytest.mark.ready
def test_two_live_copies_conflict_even_if_replay_matches_one(acc_case):
    case = acc_case
    missing, trigger, request = case.gap(count=1)
    original = case.a.snapshot()[trigger]
    conflicting = empty_batch()
    assert original != conflicting
    case.a.emit_raw([case.a.topic, trigger.to_bytes(8, "big"), conflicting])
    case.a.reply(request, eof=False)
    # Force both pending live copies through validation before retrying.
    after = case.a.request_count()
    case.a.reply(request, [], eof=True)
    case.a.request(0, after=after)
    overflow = case.replay_count("buffer_full")
    after = case.a.request_count()
    case.a.emit(trigger, copies=5000)
    retry = case.a.request(0, after=after)
    assert case.replay_count("buffer_full") > overflow
    clear = case.clear_worker(0)
    fresh = case.new_prompt()
    stored = case.prime(0, fresh, applied=False)
    after = case.a.request_count()
    history = case.a.snapshot()
    case.a.reply(retry, [(seq, history[seq]) for seq in range(clear, stored + 1)])
    case.a.request(0, after=after)
    wait_for(
        lambda: any(
            "discarded live conflicts cannot be verified" in line
            for line in case.lines()
        ),
        "unverifiable discarded live conflict rejection",
    )
    case.assert_a_credit(False, tokens=fresh, actual_cached=32)
    # This evidence cannot be repaired on the same subscription. Exhaust the
    # remaining retry, then rebuild from a genuine Clear on the replacement SUB.
    exhausted = case.replay_count("retry_exhausted")
    case.a.subscribed.clear()
    request = case.a.call(lambda: case.a.requests[-1])
    case.a.reply(request, [])
    wait_for(
        lambda: case.replay_count("retry_exhausted") > exhausted,
        "conflicted lease retired",
    )
    assert case.a.subscribed.wait(15)
    case.a.resume()
    case.clear_worker(0)
    renewed = case.new_prompt()
    case.prime(0, renewed)
    case.assert_a_credit(True, tokens=renewed, actual_cached=32)
    assert missing[0] < trigger


@pytest.mark.ready
def test_observer_without_replay_continues_after_loss(tmp_path):
    case = Scenario(tmp_path)
    try:
        case.start_workers(count=4)
        for gateway in case.gateways:
            gateway.replay_enabled = False
        case.start_router(
            worker_indices=(0, 1, 2, 3),
            pd=True,
            policy="round_robin",
            cache_workers=(),
            static_events=False,
            extra_args=(
                "--enable-program-scheduling",
                "--program-scheduling-config-json",
                json.dumps(
                    {
                        "token_capacity_per_dp_rank": 100000,
                        "enable_batch_gain_admission": False,
                        "pd": {"kv_events": True, "warm_remote": True},
                    }
                ),
            ),
        )
        proxy = case.proxies[2]
        assert proxy.subscribed.wait(15)

        def observed(sequence):
            return any(
                "live sequence advanced" in line
                and case.workers[2].instance_id in line
                and re.search(rf"\bseq={sequence}\b", line)
                for line in case.lines()
            )

        def invalidations():
            with requests.Session() as session:
                session.trust_env = False
                response = session.get(f"{case.url}/get_loads", timeout=5)
                response.raise_for_status()
                return response.json()["program_scheduling"]["warm_remote"][
                    "counters"
                ].get("source_invalidated", 0)

        baseline = proxy.append_empty()[0]
        wait_for(lambda: observed(baseline), "observer initial live watermark")
        before = invalidations()
        missing = proxy.append_empty(live=False)[0]
        proxy.append_empty()
        wait_for(lambda: invalidations() > before, "advisory state invalidated on loss")
        later = proxy.append_empty(count=2)[-1]
        wait_for(lambda: observed(later), "observer continues after missing event")
        assert later > missing
        assert all(source.request_count() == 0 for source in case.proxies)
        assert case.router.proc.poll() is None
    finally:
        case.close()


@pytest.mark.ready
def test_missing_token_information_falls_back_to_active_load(acc_case):
    case = acc_case
    case.stop_b_monitor()
    text = "a valid text completion without a working token preparation API"
    before = case.metric(
        "vllm_router_kv_placement_lookups_total", result="missing_tokens"
    )
    with case.hold_b_receipt():
        result = case.completion(text)
        assert result["worker"] == 0, "The idle worker should win ordinary load routing"
    assert result["input_tokens"] == len(text)
    assert (
        case.metric("vllm_router_kv_placement_lookups_total", result="missing_tokens")
        > before
    )
    assert sum(gateway.render_requests for gateway in case.gateways) > 0
    assert case.router.proc.poll() is None


@pytest.mark.parametrize("reason", ["decode_unbound", "decode_unpriced"])
@pytest.mark.ready
def test_decode_without_complete_prices_uses_load_fallback(tmp_path, reason):
    case = Scenario(tmp_path)
    try:
        case.start_workers(count=4)
        # The unbound candidate still serves inference; only its cache identity fails.
        if reason == "decode_unbound":
            case.workers[3].reported_hash = "sha256"
        case.start_router(
            worker_indices=(0, 1, 2, 3),
            pd=True,
            cache_workers=(0, 1, 2) if reason == "decode_unbound" else None,
        )
        prompt = case.new_prompt()
        for index in range(4):
            case.prime(index, prompt, applied=index != 3 or reason != "decode_unbound")
        # A request adapter is inference-valid in this mock, but its cache keys
        # cannot be prepared by the Router. This exercises decode_unpriced.
        extra = (
            {"prompt_adapter_request": {"prompt_adapter_id": 1}}
            if reason == "decode_unpriced"
            else None
        )
        before = case.metric("vllm_router_kv_placement_lookups_total", result=reason)
        first_tag = uuid4().hex
        gates = [ResponseGate(), ResponseGate()]
        for index, gate in zip((2, 3), gates):
            case.gateways[index].gates[first_tag] = gate
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(
                case.completion, prompt, tag=first_tag, extra=extra
            )
            try:
                chosen = wait_for(
                    lambda: next(
                        (
                            index
                            for index, gate in zip((2, 3), gates)
                            if gate.entered.is_set()
                        ),
                        None,
                    ),
                    "first Decode candidate holding its request reservation",
                )
                result = case.completion(prompt, extra=extra)
                assert result["decode_worker"] == 5 - chosen, (
                    "Unknown cache price must not make the busy candidate look free"
                )
            finally:
                for gate in gates:
                    gate.release.set()
            pending.result(timeout=15)
        assert (
            case.metric("vllm_router_kv_placement_lookups_total", result=reason)
            > before
        )
        wait_for(
            lambda: all(
                case.metric(name) == 0
                for name in (
                    "vllm_router_pd_active_prefill_tokens",
                    "vllm_router_pd_active_decode_tokens",
                    "vllm_router_pd_pending_decode_tokens",
                )
            ),
            "P/D fallback releases all token reservations",
        )
    finally:
        case.close()
