"""Declared cache-layout validation and rank-scoped hash admission."""

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from uuid import uuid4

import cbor2
import pytest
import requests

from tests.python.e2e.helpers.kv_runtime import ResponseGate, Scenario, wait_for
from tests.python.helpers.mock_worker import KV_HASH_SEED


pytestmark = [pytest.mark.ready, pytest.mark.cpu]


def layout_for(worker, *, group_size=16, partial=False, lookahead=0, adapters=()):
    return {
        "schema_version": 1,
        "adapters": list(adapters),
        "ranks": [
            {
                "rank": worker.rank,
                "model": "acc-model",
                "weight_version": "acc-v1",
                "publisher_topic": worker.events.topic.decode(),
                "instance_topic": True,
                "hash_algorithm": "sha256_cbor",
                "full_hashes": True,
                "root_hash": sha256(cbor2.dumps(KV_HASH_SEED)).hexdigest(),
                "hash_seed": KV_HASH_SEED,
                "hash_block_size": 16,
                "hash_lookahead_tokens": lookahead,
                "speculative_tokens": lookahead,
                "prefix_caching": True,
                "partial_hash_hits": partial,
                "declared_groups": 1,
                "transfer": None,
                "groups": [
                    {
                        "group_idx": 0,
                        "kind": "full_attention",
                        "spec_type": "FullAttentionSpec",
                        "block_size": group_size,
                        "prefix_cacheable": True,
                        "prefix_replay_tokens": 0,
                    }
                ],
            }
        ],
    }


@pytest.fixture
def contract_case(tmp_path):
    case = Scenario(tmp_path)
    try:
        case.start_workers()
        case.start_router(worker_indices=(1,))
        case.b_prompts.append(case.new_prompt())
        case.prime(1, case.b_prompts[0])
        yield case
    finally:
        case.close()


@pytest.mark.parametrize(
    "partial", [True, False], ids=["partial_allowed", "partial_forbidden"]
)
def test_partial_hash_store_requires_declared_support(contract_case, partial):
    case = contract_case
    worker = case.workers[0]
    worker.capabilities = layout_for(worker, group_size=64, partial=partial)
    case.register_worker(0)
    assert case.a.subscribed.wait(15)
    prompt = case.new_prompt(17)
    case.prime(0, prompt)
    with case.hold_b_receipt():
        before = len(case.lines())
        result = case.completion(prompt)
    assert result["worker"] == 0
    assert result["usage"]["prompt_tokens_details"]["cached_tokens"] == 16
    assert case.decision(0, after=before) == (1 if partial else 17)
    case.check_b()


@pytest.mark.parametrize(
    "fault",
    [
        "valid",
        "lookahead_count",
        "lookahead_width",
        "group_kind",
        "sliding_window",
        "secondary_page",
        "extra_key_count",
        "unsupported_image",
        "lora_secondary_page",
    ],
)
def test_declared_store_contract_controls_credit(contract_case, fault):
    case = contract_case
    worker = case.workers[0]
    lookahead = 1 if fault.startswith("lookahead") else 0
    worker.capabilities = layout_for(
        worker,
        group_size=64 if fault in ("secondary_page", "lora_secondary_page") else 16,
        lookahead=lookahead,
        adapters=[{"name": "acc-adapter", "path": "/acc/adapter"}],
    )

    def alter(events):
        events = deepcopy(events)
        for event in events:
            if event["type"] != "BlockStored":
                continue
            if fault == "lookahead_count":
                event["lookahead_token_ids"] = [[9]]
            elif fault == "lookahead_width":
                event["lookahead_token_ids"] = [[9, 10] for _ in event["block_hashes"]]
            elif fault == "group_kind":
                event["kv_cache_spec_kind"] = "mamba"
            elif fault == "sliding_window":
                event["kv_cache_spec_sliding_window"] = 64
            elif fault in ("secondary_page", "lora_secondary_page"):
                event["block_size"] = 32
                event["block_hashes"] = event["block_hashes"][:1]
                if fault == "lora_secondary_page":
                    event["lora_name"] = "acc-adapter"
            elif fault == "extra_key_count":
                event["extra_keys"] = [None]
            elif fault == "unsupported_image":
                event["extra_keys"] = [
                    [["unsupported-image-id", 0]] for _ in event["block_hashes"]
                ]
        return events

    worker.transform_events = alter
    case.register_worker(0)
    assert case.a.subscribed.wait(15)
    prompt = case.new_prompt()
    rejected = fault in {
        "lookahead_count",
        "lookahead_width",
        "group_kind",
        "sliding_window",
        "extra_key_count",
        "lora_secondary_page",
    }
    before = case.recovery_count("validation_failed")
    case.prime(0, prompt, applied=not rejected)
    if rejected:
        case.wait_recovery("validation_failed", before)
    case.assert_a_credit(fault == "valid", tokens=prompt, actual_cached=32)
    case.check_b()
    assert case.router.proc.poll() is None


def test_hash_fence_requires_replacement_instance_and_auto_readmits(contract_case):
    case = contract_case
    worker = case.workers[0]
    gateway = case.gateways[0]
    gateway.native_only = True
    worker.reported_hash = "sha256"
    case.register_worker(0)
    assert not case.a.subscribed.is_set()
    prompt = case.new_prompt()
    case.prime(0, prompt, applied=False)
    case.assert_a_credit(False, tokens=prompt, actual_cached=32)

    # A changed string from the already-fenced native instance is insufficient.
    worker.reported_hash = "sha256_cbor"
    requests_before = gateway.native_info_requests
    with requests.Session() as session:
        session.trust_env = False
        response = session.post(
            f"{case.url}/add_worker", params={"url": gateway.url}, timeout=15
        )
    assert response.status_code == 400 and "already exists" in response.text
    wait_for(
        lambda: gateway.native_info_requests > requests_before,
        "same-instance native recheck",
        timeout=45,
    )
    assert not case.a.subscribed.is_set()
    case.assert_a_credit(False, tokens=prompt, actual_cached=32)

    previous_id = worker.instance_id
    worker.stop()
    case.a.new_epoch()
    worker.start()
    assert worker.instance_id != previous_id
    case.clear_worker(0)
    # Preserve the registration and URL: descriptor refresh must discover replacement.
    assert case.a.subscribed.wait(45), (
        "replacement instance was not automatically readmitted"
    )
    case.assert_a_credit(False, tokens=prompt, actual_cached=0)
    fresh = case.new_prompt()
    case.prime(0, fresh)
    case.assert_a_credit(True, tokens=fresh, actual_cached=32)
    case.check_b()


def test_mixed_rank_reports_only_fence_the_mismatched_rank(tmp_path):
    """Defensive per-rank admission; ordinary vLLM DP shares one launch setting."""
    case = Scenario(tmp_path)
    try:
        case.start_workers()
        case.workers[1].rank = 1
        case.workers[1].reported_hash = "sha256"
        case.gateways[0].rank_workers = dict(enumerate(case.workers))
        case.start_router(
            worker_indices=(0,),
            cache_workers=(0,),
            extra_args=("--intra-node-data-parallel-size", "2", "--api-key", "acc-key"),
        )
        assert not case.proxies[1].subscribed.is_set()
        prompt = case.new_prompt()
        case.prime(0, prompt)
        case.prime(1, prompt, applied=False)
        before = len(case.lines())
        result = case.completion(prompt)
        assert result["rank"] == 0
        assert case.decision(0, after=before, rank=0) == 1

        # A cold, long request occupies healthy rank 0 so rank 1 must serve next.
        tag = uuid4().hex
        gate = ResponseGate()
        case.gateways[0].gates[tag] = gate
        long_prompt = case.new_prompt(1025)
        case.prime(0, long_prompt[:17])
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(case.completion, long_prompt, tag=tag)
            try:
                assert gate.entered.wait(15)
                assert case.gateways[0].received_ranks[tag] == 0
                before = len(case.lines())
                result = case.completion(prompt)
                assert result["rank"] == 1
                assert case.decision(0, after=before, rank=1) == 33
                assert result["usage"]["prompt_tokens_details"]["cached_tokens"] == 32
            finally:
                gate.release.set()
            pending.result(timeout=15)
        before = len(case.lines())
        result = case.completion(prompt)
        assert result["rank"] == 0
        assert case.decision(0, after=before, rank=0) == 1
    finally:
        case.close()
