"""Malformed transport and payload acceptance against the real Router."""

import msgpack
import pytest

from tests.python.e2e.helpers.kv_events import empty_batch
from tests.python.e2e.helpers.kv_runtime import wait_for
from tests.python.helpers.mock_worker import kv_store


pytestmark = [pytest.mark.ready, pytest.mark.cpu]
MAX_EVENT_BYTES = 64 * 1024 * 1024


def rebuild_after_rejection(case):
    """Use an authentic Clear beyond the rejected frame, then fresh cache data."""
    case.a.append_empty(count=2, live=False)
    clear = case.clear_worker(0)
    fresh = case.new_prompt()
    case.prime(0, fresh, applied=False)
    case.a.truncate_before(clear)
    barrier = case.recovery_count("clear_barrier")
    case.recover()
    case.wait_recovery("clear_barrier", barrier)
    case.assert_a_credit(True, tokens=fresh, actual_cached=32)
    case.check_b()
    assert case.router.proc.poll() is None


@pytest.mark.parametrize(
    "fault",
    ["missing_payload", "bad_sequence_width", "negative", "garbage", "wrong_shape"],
)
def test_invalid_live_message_revokes_only_affected_source(acc_case, fault):
    case = acc_case
    case.pause_a()
    before = case.recovery_count("validation_failed")
    sequence = (case.a.last_sequence() + 1).to_bytes(8, "big", signed=True)
    frames = [case.a.topic, sequence, empty_batch()]
    if fault == "missing_payload":
        frames.pop()
    elif fault == "bad_sequence_width":
        frames[1] = b"short"
    elif fault == "negative":
        frames[1] = (-3).to_bytes(8, "big", signed=True)
    elif fault == "garbage":
        frames[2] = b"\xc1"
    else:
        frames[2] = msgpack.packb({"not": "a KV batch"})
    case.a.emit_raw(frames)
    case.wait_recovery("validation_failed", before)
    reason = (
        "decode_failed" if fault in ("garbage", "wrong_shape") else "invalid_envelope"
    )
    assert case.metric("vllm_router_kv_batch_rejections_total", reason=reason) == 1
    case.assert_a_credit(False, actual_cached=32)
    case.check_b()
    rebuild_after_rejection(case)


@pytest.mark.parametrize("fault", ["envelope", "sequence_width", "topic"])
def test_invalid_replay_message_is_rejected_and_recoverable(acc_case, fault):
    case = acc_case
    missing, _, request = case.gap()
    before = case.recovery_count("replay_failed")
    failed = case.replay_count("failed")
    exhausted = case.recovery_count("retry_exhausted")
    replies = case.a.request_count()
    frames = [b"", request.topic, missing[0].to_bytes(8, "big"), empty_batch()]
    if fault == "envelope":
        frames[0] = b"unexpected"
    elif fault == "sequence_width":
        frames[2] = b"short"
    else:
        frames[1] = b"other-publisher"
    case.a.reply_raw(request, frames)
    case.wait_recovery("replay_failed", before)
    assert case.replay_count("failed") > failed
    assert case.recovery_count("retry_exhausted") == exhausted
    case.a.request(0, after=replies)
    case.assert_a_credit(False, actual_cached=32)
    case.check_b()
    rebuild_after_rejection(case)


@pytest.mark.parametrize("channel", ["live", "replay"])
def test_oversized_frame_does_not_crash_or_revive_credit(acc_case, channel):
    case = acc_case
    if channel == "live":
        case.pause_a()
        before = case.recovery_count("incarnation_reset")
        case.a.subscribed.clear()
        case.a.emit_raw(
            [
                case.a.topic,
                (case.a.last_sequence() + 1).to_bytes(8, "big"),
                b"x" * (MAX_EVENT_BYTES + 1),
            ]
        )
        case.wait_recovery("incarnation_reset", before)
        assert case.a.subscribed.wait(15)
    else:
        missing, _, request = case.gap()
        before = case.replay_count("failed")
        case.a.reply_raw(
            request,
            [
                b"",
                request.topic,
                missing[0].to_bytes(8, "big"),
                b"x" * (MAX_EVENT_BYTES + 1),
            ],
        )
        wait_for(
            lambda: case.replay_count("failed") > before,
            "oversized replay rejected by transport",
        )
    case.assert_a_credit(False, actual_cached=32)
    case.check_b()
    rebuild_after_rejection(case)


@pytest.mark.parametrize("operation", ["store", "remove"])
def test_integer_hash_rejection_is_logged_once(acc_case, operation):
    case = acc_case
    case.pause_a()
    event = kv_store(case.new_prompt()[:32], 16)
    event["block_hashes"] = [7, 8]
    if operation == "remove":
        event = {
            "type": "BlockRemoved",
            "block_hashes": [7],
            "medium": "GPU",
            "group_idx": 0,
        }
    before = case.recovery_count("validation_failed")
    requests_before = case.a.request_count()
    sequence = case.a.publish_worker_events([event])
    case.a.emit(sequence)
    case.wait_recovery("validation_failed", before)
    assert (
        case.metric(
            "vllm_router_kv_events_total",
            event_type="stored" if operation == "store" else "removed",
            status="invalid_block",
        )
        == 1
    )
    first = case.a.request(0, after=requests_before)
    # Replay repeats the same unsupported event on the same stream lease.
    after = case.a.request_count()
    case.a.reply(first)
    case.a.request(0, after=after)
    notices = [
        line
        for line in case.lines()
        if "KV event source publishes integer block hashes" in line
    ]
    assert len(notices) == 1, notices
    case.assert_a_credit(False, actual_cached=32)
    rebuild_after_rejection(case)
