"""PR #622 recovery scenarios with the real Router and CPU mock workers.

A and B model cache hits and emit the normal KV event payloads. A held B
response keeps its Router reservation active, making an A probe deterministic
while both workers stay online. The natural-routing case leaves both unheld.
"""

from __future__ import annotations

import json
import time

import pytest
import requests


pytestmark = [pytest.mark.ready, pytest.mark.cpu]


def _batches(proxy, sequences):
    history = proxy.snapshot()
    return [(seq, history[seq]) for seq in sequences]


def _paused(case):
    case.assert_a_credit(False, actual_cached=32)
    case.check_b(updates=True)


def _restored(case):
    case.recover()
    case.assert_a_credit(True, actual_cached=32)


@pytest.mark.parametrize("missing_count", [1, 3], ids=["single", "multiple"])
def test_01_live_gap_isolated_to_a(acc_case, missing_count):
    """A retains 32 cached tokens; missing events revoke only A's credit."""
    case = acc_case
    case.gap(count=missing_count)
    _paused(case)
    applied = case.recovery_count("replay_applied")
    _restored(case)
    assert case.recovery_count("replay_applied") > applied


def test_missing_store_is_indexed_only_after_replay(acc_case):
    case = acc_case
    case.pause_a()
    after = case.a.request_count()
    prompt = case.new_prompt()
    stored = case.prime(0, prompt, applied=False)
    case.a.append_empty()
    case.a.request(stored, after=after)
    case.assert_a_credit(False, tokens=prompt, actual_cached=32)
    case.recover()
    case.assert_a_credit(True, tokens=prompt, actual_cached=32)


@pytest.mark.parametrize("operation", ["clear", "evict"])
def test_02_missing_cache_removal_is_replayed(acc_case, operation):
    """Drop a worker Clear or eviction while B continues processing requests."""
    from tests.python.e2e.helpers.kv_events import batch_events
    from tests.python.e2e.helpers.kv_runtime import wait_for

    case = acc_case
    target = case.a_prompts[0]
    case.pause_a()
    before = case.a.last_sequence()
    requests_before = case.a.request_count()
    if operation == "clear":
        case.clear_worker(0)
    else:
        target_hashes = {
            digest
            for payload in case.a.snapshot().values()
            for event in batch_events(payload)
            if event["type"] == "BlockStored" and event["token_ids"][:32] == target[:32]
            for digest in event["block_hashes"]
        }
        assert target_hashes, "Target's worker Store was not captured"
        for _ in range(16):
            case.prime(0, case.new_prompt(1025), applied=False)
            removed = {
                digest
                for payload in case.a.events_after(before).values()
                for event in batch_events(payload)
                if event["type"] == "BlockRemoved"
                for digest in event["block_hashes"]
            }
            if target_hashes & removed:
                break
        else:
            pytest.fail("Native cache pressure did not evict the target prefix")
    trigger = case.a.append_empty()[0]
    request = case.a.request(before + 1, after=requests_before)
    after_log = len(case.lines())
    case.a.reply(request, _batches(case.a, range(request.start, trigger + 1)))
    case.wait_sequence(0, trigger, after=after_log)
    case.assert_a_credit(False, tokens=target, actual_cached=0)
    case.check_b(updates=True)
    wait_for(
        lambda: case.a.last_sequence() > trigger,
        "worker re-insertion after cold request",
    )
    case.recover()
    case.assert_a_credit(True, tokens=target, actual_cached=32)


def test_03_early_eof_retries_from_unapplied_event(acc_case):
    case = acc_case
    missing, _, request = case.gap()
    failed = case.recovery_count("replay_failed")
    exhausted = case.recovery_count("retry_exhausted")
    failed_outcomes = case.replay_count("failed")
    after = case.a.request_count()
    case.a.reply(request, _batches(case.a, missing[:1]))
    retry = case.a.request(missing[1], after=after)
    assert retry.start == missing[1]
    # The gap already suspended the stream: a partial reply does not perform
    # another Live -> Replaying transition, but its failed outcome is counted.
    assert case.recovery_count("replay_failed") == failed
    assert case.recovery_count("retry_exhausted") == exhausted
    assert case.replay_count("failed") > failed_outcomes
    _paused(case)
    _restored(case)


@pytest.mark.timing_sensitive
def test_04_five_second_idle_timeout_preserves_progress(acc_case):
    case = acc_case
    missing, _, request = case.gap()
    failed = case.recovery_count("replay_failed")
    exhausted = case.recovery_count("retry_exhausted")
    failed_outcomes = case.replay_count("failed")
    after = case.a.request_count()
    case.a.reply(request, _batches(case.a, missing[:1]), eof=False)
    _paused(case)
    retry = case.a.request(missing[1], after=after, timeout=10)
    elapsed = retry.received_at - request.received_at
    assert 4.5 <= elapsed <= 9, f"Unexpected production idle timeout: {elapsed:.3f}s"
    assert case.recovery_count("replay_failed") == failed
    assert case.recovery_count("retry_exhausted") == exhausted
    assert case.replay_count("failed") > failed_outcomes
    _restored(case)


@pytest.mark.timing_sensitive
def test_05_progress_renews_idle_deadline(acc_case):
    case = acc_case
    missing, trigger, request = case.gap()
    after = case.a.request_count()
    after_log = len(case.lines())
    case.a.reply(request, _batches(case.a, [*missing, trigger]), interval=3)
    _paused(case)
    case.wait_sequence(0, trigger, after=after_log, timeout=14)
    assert time.monotonic() - request.received_at >= 8
    # Successful catch-up can cause later idle reconciliation, so only retries
    # received during this deliberately slow nine-second reply are failures.
    retries = case.a.call(lambda: list(case.a.requests[after:]))
    assert not [r for r in retries if r.received_at < request.received_at + 8.5]
    case.a.resume()
    case.assert_a_credit(True, actual_cached=32)
    case.check_b(updates=True)


@pytest.mark.parametrize(
    "acc_case", [False, True], indirect=True, ids=["compatible", "strict"]
)
def test_06_retry_budget_uses_configured_recovery_mode(acc_case):
    from tests.python.e2e.helpers.kv_events import batch_events
    from tests.python.e2e.helpers.kv_runtime import wait_for

    case = acc_case
    missing, trigger, request = case.gap()
    requests_before_attempts = case.a.request_count() - 1
    for failure in range(3):
        after = case.a.request_count()
        if failure == 2:
            # The old acknowledgment must not satisfy the replacement SUB wait.
            case.a.subscribed.clear()
        case.a.reply(request, [])
        if failure < 2:
            request = case.a.request(missing[0], after=after)

    def exhausted_after_three_attempts():
        attempts = case.a.request_count() - requests_before_attempts
        assert attempts == 3, f"Expected exactly 3 replay attempts, observed {attempts}"
        return (
            case.metric(
                "vllm_router_kv_replay_outcomes_total", outcome="retry_exhausted"
            )
            >= 1
        )

    wait_for(
        exhausted_after_three_attempts, "replay exhaustion after exactly 3 attempts"
    )
    assert case.a.request_count() - requests_before_attempts == 3
    assert case.a.subscribed.wait(15), (
        "Router did not establish the replacement KV subscription"
    )
    wait_for(
        lambda: case.metric("vllm_router_kv_source_state", state="fallback") == 1,
        "only the exhausted source in fallback",
    )
    case.assert_a_credit(False, actual_cached=32)
    case.check_b(updates=True)
    # A genuinely new Store, created after the fresh SUB connection, supplies
    # fresh evidence only in compatible mode. Strict mode waits for Clear.
    fresh = case.new_prompt()
    fresh_before = case.recovery_count("fresh_observation")
    store_seq = case.prime(0, fresh, applied=False)
    assert any(
        event["type"] == "BlockStored"
        for event in batch_events(case.a.snapshot()[store_seq])
    )
    case.a.emit(store_seq)
    if case.strict:
        case.assert_a_credit(False, tokens=fresh, actual_cached=32)
    else:
        # Fresh-view admission bypasses the normal sequence-advance log.
        wait_for(
            lambda: any(
                "verified default KV hash root" in line
                and f"source={case.workers[0].instance_id}" in line
                and f"seq={store_seq}" in line
                for line in case.lines()
            ),
            "fresh Store validated after replay exhaustion",
        )
        case.assert_a_credit(True, tokens=fresh, actual_cached=32)
        case.wait_recovery("fresh_observation", fresh_before)
    case.a.resume()
    case.clear_worker(0)
    renewed = case.new_prompt()
    case.prime(0, renewed)
    case.assert_a_credit(True, tokens=renewed, actual_cached=32)
    wait_for(
        lambda: case.metric("vllm_router_kv_source_state", state="exact") == 2,
        "both sources exact after clear",
    )
    assert trigger > missing[0]


def test_07_truncated_history_recovers_from_worker_clear(acc_case):
    case = acc_case
    case.gap()
    clear = case.clear_worker(0)
    fresh = case.new_prompt()
    case.prime(0, fresh, applied=False)
    case.a.truncate_before(clear)
    case.check_b(updates=True)
    barrier = case.recovery_count("clear_barrier")
    case.recover()
    assert case.recovery_count("clear_barrier") > barrier
    case.assert_a_credit(True, tokens=fresh, actual_cached=32)


def test_08_clear_still_requires_complete_tail(acc_case):
    case = acc_case
    _, _, request = case.gap()
    clear = case.clear_worker(0)
    fresh = case.new_prompt()
    stored = case.prime(0, fresh, applied=False)
    missing, highest = case.a.append_empty(count=2, live=False)
    after = case.a.request_count()
    sequence = [*range(clear, stored + 1), highest]
    case.a.reply(request, _batches(case.a, sequence))
    retry = case.a.request(0, after=after)
    after = case.a.request_count()
    # A later short reply must not erase the previously observed high watermark.
    case.a.reply(retry, _batches(case.a, range(clear, stored + 1)))
    case.a.request(missing, after=after)
    case.assert_a_credit(False, tokens=fresh, actual_cached=32)
    case.check_b(updates=True)
    barrier = case.recovery_count("clear_barrier")
    case.recover()
    assert case.recovery_count("clear_barrier") > barrier
    case.assert_a_credit(True, tokens=fresh, actual_cached=32)


def test_09_identical_live_replay_overlap(acc_case):
    case = acc_case
    missing, trigger, request = case.gap()
    case.a.emit(trigger, copies=3)
    after = len(case.lines())
    case.a.reply(request, _batches(case.a, [*missing, trigger]))
    case.wait_sequence(0, trigger, after=after)
    case.a.resume()
    case.assert_a_credit(True, actual_cached=32)
    case.check_b(updates=True)


def test_10_conflicting_overlap_survives_retry(acc_case):
    from tests.python.e2e.helpers.kv_events import empty_batch

    case = acc_case
    missing, trigger, request = case.gap()
    history = case.a.snapshot()
    after = case.a.request_count()
    batches = _batches(case.a, missing) + [(trigger, empty_batch())]
    assert batches[-1][1] != history[trigger]
    case.a.reply(request, batches)
    case.a.request(0, after=after)
    _paused(case)
    _restored(case)


@pytest.mark.parametrize("conflicting", [False, True], ids=["matching", "conflicting"])
def test_11_long_replay_keeps_old_overlap_evidence(acc_case, conflicting):
    from tests.python.e2e.helpers.kv_events import empty_batch

    case = acc_case
    missing, trigger, request = case.gap(count=1)
    later = case.a.append_empty(count=5000, live=False)
    batches = _batches(case.a, [*missing, trigger, *later])
    if conflicting:
        batches[1] = (trigger, empty_batch())
    after = case.a.request_count()
    after_log = len(case.lines())
    case.a.reply(request, batches)
    if conflicting:
        case.a.request(0, after=after)
        _paused(case)
        _restored(case)
    else:
        case.wait_sequence(0, later[-1], after=after_log)
        case.a.resume()
        case.assert_a_credit(True, actual_cached=32)
        case.check_b(updates=True)


@pytest.mark.parametrize("acc_case", [True], indirect=True, ids=["strict"])
def test_12_live_buffer_overflow_preserves_known_conflict(acc_case):
    from tests.python.e2e.helpers.kv_events import empty_batch

    case = acc_case
    missing, trigger, request = case.gap(count=1)
    case.a.reply(
        request, _batches(case.a, missing) + [(trigger, empty_batch())], eof=False
    )
    # The conflicting replay payload has been processed once another reply is
    # requested. Keep that conflict through the following live-buffer overflow.
    after = case.a.request_count()
    case.a.reply(request, [], eof=True)
    case.a.request(0, after=after)
    after = case.a.request_count()
    case.a.emit(trigger, copies=5000)
    case.a.request(0, after=after, timeout=4)
    assert (
        case.metric("vllm_router_kv_replay_outcomes_total", outcome="buffer_full") >= 1
    )
    clear = case.clear_worker(0)
    fresh = case.new_prompt()
    stored = case.prime(0, fresh, applied=False)
    after = case.a.request_count()
    request = case.a.call(lambda: case.a.requests[-1])
    case.a.reply(request, _batches(case.a, range(clear, stored + 1)))
    case.a.request(0, after=after)
    case.assert_a_credit(False, tokens=fresh, actual_cached=32)
    case.check_b(updates=True)
    case.recover()
    case.assert_a_credit(True, tokens=fresh, actual_cached=32)


def test_13_disconnect_during_replay_fences_old_reply(acc_case):
    from tests.python.e2e.helpers.kv_runtime import wait_for

    case = acc_case
    missing, trigger, request = case.gap()
    case.a.reply(request, _batches(case.a, missing[:1]), eof=False)
    resets = case.metric(
        "vllm_router_kv_source_recovery_events_total", reason="incarnation_reset"
    )
    case.a.disconnect_live()
    wait_for(
        lambda: (
            case.metric(
                "vllm_router_kv_source_recovery_events_total",
                reason="incarnation_reset",
            )
            > resets
        ),
        "publisher disconnect observed by Router",
    )
    case.a.reply(request, _batches(case.a, [missing[1], trigger]))
    _paused(case)
    case.a.reconnect_live()
    _restored(case)


def test_14_worker_replacement_rejects_old_cache_evidence(acc_case):
    from tests.python.e2e.helpers.kv_events import batch_events
    from tests.python.e2e.helpers.kv_runtime import wait_for

    case = acc_case
    target = case.a_prompts.pop()
    old_store = next(
        (seq, body)
        for seq, body in case.a.snapshot().items()
        if any(
            event["type"] == "BlockStored" and event["token_ids"][:32] == target[:32]
            for event in batch_events(body)
        )
    )
    _, _, old_request = case.gap()
    case.check_b(updates=True)
    case.register_worker(0, add=False)
    case.workers[0].stop()
    after_log = len(case.lines())
    case.a.new_epoch()
    case.workers[0].start()
    case.clear_worker(0)
    case.register_worker(0)
    assert case.a.subscribed.wait(15)
    case.a.reply(old_request, [old_store])
    before_store = case.a.last_sequence()
    case.assert_a_credit(False, tokens=target, actual_cached=0)
    stored = wait_for(
        lambda: next(
            (
                seq
                for seq, body in case.a.events_after(before_store).items()
                if any(
                    event["type"] == "BlockStored"
                    and event["token_ids"][:32] == target[:32]
                    for event in batch_events(body)
                )
            ),
            None,
        ),
        "replacement worker Store for the cold request",
    )
    case.wait_sequence(0, stored, after=after_log)
    case.assert_a_credit(True, tokens=target, actual_cached=32)
    case.check_b(updates=True)


def test_15_repeated_faults_recover(acc_case):
    case = acc_case
    memory = [case.rss_bytes()]
    for _ in range(4):
        case.gap()
        _paused(case)
        _restored(case)
        memory.append(case.rss_bytes())
    (case.directory / "recovery-rss.json").write_text(
        json.dumps(
            {
                "samples_bytes": memory,
                "unavailable_reason": (
                    "procfs status or VmRSS is unavailable" if None in memory else None
                ),
            }
        ),
        encoding="utf-8",
    )
    assert case.router.proc.poll() is None


def test_16_measure_routing_during_cache_credit_suspension(acc_case):
    """Measure cold-B diversion using fresh A-only prefixes, with normal routing."""
    from tests.python.e2e.helpers.kv_runtime import wait_for

    case = acc_case
    # Keep B's health probes separate from the measured requests: while a cold
    # request occupies B, a healthy Router may legitimately send a probe to A.
    case.check_b(updates=True, prompt_tokens=2049)

    def released():
        with requests.Session() as session:
            session.trust_env = False
            response = session.get(f"{case.url}/workers", timeout=5)
            response.raise_for_status()
            workers = response.json()["workers"]
        assert len(workers) == len(case.workers), workers
        return all(worker["load"] == 0 for worker in workers)

    prompts = [case.new_prompt(1025) for _ in range(10)]
    for tokens in prompts:
        case.prime(0, tokens)
    baseline = case.completion(prompts[0], stream=True)
    assert baseline["worker"] == 0, baseline
    case.gap()
    case.check_b()
    during = []
    for tokens in prompts[1:-1]:
        with case.b_lock:
            wait_for(released, "previous request reservations released")
            before = len(case.lines())
            observation = case.completion(tokens, stream=True)
            wait_for(released, "measured request reservations released")
        observation["new_prefill_tokens"] = case.decision(
            observation["worker"], after=before, input_tokens=len(tokens)
        )
        assert observation["new_prefill_tokens"] == len(tokens), observation
        cached = (
            observation["usage"].get("prompt_tokens_details", {}).get("cached_tokens")
        )
        assert cached == (1024 if observation["worker"] == 0 else 0), observation
        during.append(observation)
        case.check_b()
    case.recover()
    restored = case.completion(prompts[-1], stream=True)
    assert restored["worker"] == 0, restored
    result = {"baseline": baseline, "suspended": during, "restored": restored}
    print(f"[acc] measured fault-period routing: {json.dumps(result)}", flush=True)
