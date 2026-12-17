"""Check reuse against configured prefix lengths and cache match boundaries."""

from types import SimpleNamespace

import pytest

from tests.python.e2e.function.kv_aware.config import load_hybrid_kv_aware_cases
from tests.python.e2e.function.kv_aware.request_builder import (
    build_hybrid_prefix_requests,
)
from tests.python.e2e.function.kv_aware.test_kv_aware_hybrid_prefix_cache import (
    _assert_prefix_reuse,
    _prefix_probes,
)

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


@pytest.mark.parametrize("prefill_backoff", [0, 1])
@pytest.mark.parametrize(
    "warm_blocks,partial_blocks,shared_warm,warm_reuse,partial_reuse",
    [
        (3.5, 2, 5488, 5488, 3136),
        (1.1, 1, 1724, 1712, 1568),
        (1.2, 1.1, 1881, 1872, 1712),
        (2, 1, 3136, 3136, 1568),
    ],
)
def test_configured_probes_keep_a_new_token_on_prefill(
    prefill_backoff, warm_blocks, partial_blocks, shared_warm, warm_reuse, partial_reuse
):
    stack = SimpleNamespace(
        model="Flash Next FP8",
        cache_block_size=1568,
        cache_match_unit=16,
        prefill_backoff=prefill_backoff,
        speculative_tokens=0,
        max_model_len=8192,
        prefix_blocks={"warm": warm_blocks, "partial": partial_blocks},
    )
    probes, _ = _prefix_probes(stack)
    prime, warm = probes["warm_prime"], probes["warm"]
    shared = next(i for i, pair in enumerate(zip(prime, warm)) if pair[0] != pair[1])
    assert shared == shared_warm
    prefill_end = len(warm) - prefill_backoff
    assert warm[shared:prefill_end] == [4002]
    _assert_prefix_reuse(
        stack, {"warm": warm_reuse, "partial": partial_reuse, "cold": 0}, probes
    )


def test_flash_case_rejects_three_full_blocks():
    stack = SimpleNamespace(
        cache_block_size=1568,
        cache_match_unit=16,
        prefix_blocks={"warm": 3.5, "partial": 2},
    )
    probes = build_hybrid_prefix_requests(1568, prefix_blocks=stack.prefix_blocks)
    # These equal Router/worker counts pass the old warm > partial assertion.
    with pytest.raises(AssertionError, match="warm: expected 5488.*got 4704"):
        _assert_prefix_reuse(stack, {"warm": 4704, "partial": 3136, "cold": 0}, probes)
    _assert_prefix_reuse(stack, {"warm": 5488, "partial": 3136, "cold": 0}, probes)


def test_flash_coverage_keeps_fine_grained_matching_enabled():
    case = load_hybrid_kv_aware_cases()["qwen3_8_flash_next_fp8"]
    (rank,) = case["router_params"]["--kv-hybrid-layout"]["ranks"]
    assert rank["partial_hash_hits"] is True
    assert case["worker_params"]["prefix_match_unit"] == rank["hash_block_size"] == 16
    assert case["prefix_blocks"]["warm"] % 1 != 0


def test_whole_block_cases_keep_their_existing_contract():
    stack = SimpleNamespace(cache_block_size=256, prefix_blocks=None)
    _assert_prefix_reuse(
        stack,
        {"warm": 768, "partial": 512, "cold": 0},
        build_hybrid_prefix_requests(256),
    )


def test_configured_prefixes_can_land_in_the_same_whole_block():
    stack = SimpleNamespace(
        cache_match_unit=256, prefix_blocks={"warm": 1.2, "partial": 1.1}
    )
    probes = build_hybrid_prefix_requests(256, prefix_blocks=stack.prefix_blocks)
    _assert_prefix_reuse(stack, {"warm": 256, "partial": 256, "cold": 0}, probes)


@pytest.mark.parametrize(
    "name,case",
    [
        pytest.param(name, case, id=name)
        for name, case in sorted(load_hybrid_kv_aware_cases().items())
    ],
)
def test_every_hybrid_case_declares_prefix_lengths(name, case):
    sizes = case["prefix_blocks"]
    assert set(sizes) == {"warm", "partial"}, name
    assert 0 < sizes["partial"] < sizes["warm"], name


@pytest.mark.parametrize(
    "block_size,warm,partial", [(64, 192, 128), (256, 768, 512), (832, 2496, 1664)]
)
def test_whole_block_layout_rounds_down_fractional_prefixes(block_size, warm, partial):
    stack = SimpleNamespace(
        cache_match_unit=block_size, prefix_blocks={"warm": 3.5, "partial": 2}
    )
    probes = build_hybrid_prefix_requests(block_size, prefix_blocks=stack.prefix_blocks)
    _assert_prefix_reuse(stack, {"warm": warm, "partial": partial, "cold": 0}, probes)


@pytest.mark.parametrize(
    "case_name,warm,partial",
    [("qwen3_8_27b-mtp", 2784, 1584), ("qwen3_8_flash_next_fp8-mtp", 2800, 1600)],
)
def test_mtp_drops_a_lookup_unit_only_when_declared(case_name, warm, partial):
    case = load_hybrid_kv_aware_cases()[case_name]
    (rank,) = case["router_params"]["--kv-hybrid-layout"]["ranks"]
    assert rank["speculative_tokens"] == 3
    # A common synthetic block size isolates tail-drop behavior across layouts.
    stack = SimpleNamespace(
        cache_match_unit=16,
        cache_tail_drop_tokens=16 if rank["tail_drop_groups"] else 0,
        prefix_blocks=case["prefix_blocks"],
    )
    probes = build_hybrid_prefix_requests(800, prefix_blocks=stack.prefix_blocks)
    _assert_prefix_reuse(stack, {"warm": warm, "partial": partial, "cold": 0}, probes)


def test_merge_request_shape_stays_unchanged():
    probes = build_hybrid_prefix_requests(256)
    assert len(probes["warm"]) == len(probes["warm_prime"]) == 897
    assert probes["warm"][-1] == 4002
    assert probes["warm_prime"][-1] == 4001


def test_other_pd_cases_keep_their_original_warm_inputs():
    probes = build_hybrid_prefix_requests(256, prefill_backoff=1)
    assert len(probes["warm"]) == len(probes["warm_prime"]) == 897
    assert probes["warm"][-1] == 4002
    assert probes["warm_prime"][-1] == 4001
    assert probes["partial"][-2:] == [4003, 4004]


def test_decimal_block_counts_do_not_lose_a_token_to_float_rounding():
    probes = build_hybrid_prefix_requests(
        100, prefix_blocks={"warm": 1.15, "partial": 1.1}
    )
    assert len(probes["warm"]) == 116
    assert len(probes["partial"]) == 111


@pytest.mark.parametrize("prefix_blocks", [{"warm": 1.1}, {"warm": 1.1, "partial": 2}])
def test_invalid_prefix_sizes_fail_before_launch(prefix_blocks):
    with pytest.raises(ValueError, match="prefix_blocks"):
        build_hybrid_prefix_requests(1568, prefix_blocks=prefix_blocks)
