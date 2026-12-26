"""PR #514 hash admission against the real Router with mock worker reports."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from tests.python.e2e.helpers.kv_runtime import ResponseGate, Scenario, wait_for


pytestmark = [pytest.mark.ready, pytest.mark.cpu]


@pytest.fixture
def admission_case(tmp_path):
    case = Scenario(tmp_path)
    try:
        case.start_workers()
        case.start_router(worker_indices=(1,))
        case.b_prompts.append(case.new_prompt())
        case.prime(1, case.b_prompts[0])
        case.check_b()
        case.start_b_monitor()
        yield case
    finally:
        case.close()


def assert_hash_rejected(case, reported):
    def rejection():
        return any(
            "KV credit disabled for incompatible worker prefix hash algorithm" in line
            and case.gateways[0].url in line
            and 'expected="sha256_cbor"' in line
            and f'reported="{reported}"' in line
            and "rank=0" in line
            for line in case.lines()
        )

    wait_for(rejection, f"hash rejection for {reported}")
    assert not case.a.subscribed.is_set()


@pytest.mark.parametrize(
    ("reported", "eligible"),
    [
        ("sha256_cbor", True),
        ("sha256", False),
        ("xxhash", False),
        ("xxhash_cbor", False),
    ],
)
def test_reported_hash_controls_only_a_credit(admission_case, reported, eligible):
    case = admission_case
    case.workers[0].reported_hash = reported
    case.register_worker(0)
    if eligible:
        assert case.a.subscribed.wait(15)
    else:
        assert_hash_rejected(case, reported)
    target = case.new_prompt()
    case.prime(0, target, applied=eligible)
    case.assert_a_credit(eligible, tokens=target, actual_cached=32)
    case.check_b(updates=True)


def test_explicit_readd_restores_credit_after_hash_correction(admission_case):
    case = admission_case
    a = case.workers[0]
    a.reported_hash = "sha256"
    case.register_worker(0)
    assert_hash_rejected(case, "sha256")
    original = case.new_prompt()
    case.prime(0, original, applied=False)
    case.assert_a_credit(False, tokens=original, actual_cached=32)
    case.check_b()

    case.register_worker(0, add=False)
    a.stop()
    case.a.new_epoch()
    a.reported_hash = "sha256_cbor"
    a.start()
    case.clear_worker(0)
    case.register_worker(0)
    assert case.a.subscribed.wait(15)
    case.assert_a_credit(False, tokens=original, actual_cached=0)
    new_prompt = case.new_prompt()
    case.prime(0, new_prompt)
    case.assert_a_credit(True, tokens=new_prompt, actual_cached=32)
    case.check_b(updates=True)


@pytest.mark.parametrize("valid_event_hash", [True, False], ids=["valid", "invalid"])
def test_missing_hash_uses_event_validation(admission_case, valid_event_hash):
    case = admission_case
    case.workers[0].reported_hash = None
    case.workers[0].valid_event_hash = valid_event_hash
    case.register_worker(0)
    assert case.a.subscribed.wait(15)
    target = case.new_prompt()
    case.prime(0, target, applied=valid_event_hash)
    if not valid_event_hash:
        wait_for(
            lambda: any(
                "default KV hash root does not match" in line for line in case.lines()
            ),
            "rejection of the incompatible root event",
        )
        assert (
            case.metric(
                "vllm_router_kv_events_total",
                event_type="stored",
                status="root_hash_mismatch",
            )
            >= 1
        )
    case.assert_a_credit(valid_event_hash, tokens=target, actual_cached=32)
    case.check_b()


@pytest.mark.parametrize("fault", ["timeout", "http_error"])
def test_optional_hash_probe_failure_keeps_worker_usable(admission_case, fault):
    case = admission_case
    gateway = case.gateways[0]
    if fault == "timeout":
        gate = ResponseGate()
        gateway.metrics_gate = gate
        with ThreadPoolExecutor(max_workers=1) as executor:
            registration = executor.submit(case.register_worker, 0)
            try:
                assert gate.entered.wait(10), "Router did not query metrics"
                case.check_b()
                registration.result(timeout=10)
            finally:
                gate.release.set()
        expected_log = "Optional KV hash probe timed out"
    else:
        gateway.metrics_status = 503
        case.register_worker(0)
        expected_log = "Optional KV hash probe failed"

    wait_for(lambda: any(expected_log in line for line in case.lines()), expected_log)
    assert gateway.metrics_requests == 1
    assert case.a.subscribed.wait(15)
    target = case.new_prompt()
    case.prime(0, target)
    case.assert_a_credit(True, tokens=target, actual_cached=32)
    case.check_b()


def test_load_only_worker_still_serves_model_alias(tmp_path):
    case = Scenario(tmp_path)
    try:
        case.start_workers(a_hash="sha256")
        case.start_router(worker_indices=(0,), cache_workers=())
        assert_hash_rejected(case, "sha256")
        target = case.new_prompt()
        case.prime(0, target, applied=False)
        before = len(case.lines())
        result = case.completion(target, model="acc-alias")
        assert result["worker"] == 0
        assert result["usage"]["prompt_tokens_details"]["cached_tokens"] == 32
        assert case.decision(0, after=before) == len(target)
    finally:
        case.close()
