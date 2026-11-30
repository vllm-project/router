"""Build request inputs for the KV-aware functional tests."""

from __future__ import annotations

from fractions import Fraction

from tests.python.e2e.function.kv_aware.config import (
    KV_AWARE_LANE_A_PREFIX,
    KV_AWARE_LANE_B_PREFIX,
)


def lane_prefix(lane: str) -> str:
    """Return one of the two independent prefixes for the dual-lane test."""
    if lane == "A":
        return KV_AWARE_LANE_A_PREFIX
    if lane == "B":
        return KV_AWARE_LANE_B_PREFIX
    raise ValueError(f"unknown lane {lane!r}")


def lane_prime_user(lane: str) -> str:
    """Build the direct-to-worker priming prompt for the dual-lane test."""
    return lane_prefix(lane) + f" Prime lane {lane} on one worker."


def lane_reuse_user(lane: str, *, round_index: int = 1) -> str:
    """Build a dual-lane probe that keeps the primed prefix and varies its tail."""
    return lane_prefix(lane) + (
        f" Follow-up lane {lane} round {round_index} same prefix block."
    )


def build_hybrid_prefix_requests(
    block_size: int,
    *,
    prefill_backoff: int = 0,
    prefix_blocks: dict[str, float] | None = None,
) -> dict[str, list[int]]:
    """Build the priming prompts and token-ID probes for the hybrid reuse test."""
    if prefix_blocks is None:
        warm_tokens = 3 * block_size + block_size // 2
        partial_tokens = 2 * block_size
    else:
        if set(prefix_blocks) != {"warm", "partial"}:
            raise ValueError("prefix_blocks must define warm and partial block counts")
        warm_tokens, partial_tokens = (
            int(Fraction(str(prefix_blocks[probe])) * block_size)
            for probe in ("warm", "partial")
        )
        if not 0 < partial_tokens < warm_tokens:
            raise ValueError("prefix_blocks must produce 0 < partial < warm tokens")
    prefix = list(range(1000, 1000 + warm_tokens))
    partial_prefix = prefix[:partial_tokens]
    # Explicit probes leave a new token on Prefill after NIXL reserves the
    # tail for Decode. Cases without prefix_blocks retain their original inputs.
    warm_backoff = prefill_backoff if prefix_blocks is not None else 0
    warm_prime_tail = list(range(4011, 4011 + warm_backoff))
    warm_tail = list(range(4012, 4012 + warm_backoff))
    # The shorter probe always leaves a new token on Prefill.
    partial_tail = list(range(4003, 4004 + prefill_backoff))
    return {
        "partial_prime": [*partial_prefix, 4000],
        "warm_prime": [*prefix, 4001, *warm_prime_tail],
        "warm": [*prefix, 4002, *warm_tail],
        "partial": [*partial_prefix, *partial_tail],
        "cold": list(range(5000, 5001 + block_size)),
    }


def shared_prefix_length(first: list[int], second: list[int]) -> int:
    for index, (left, right) in enumerate(zip(first, second)):
        if left != right:
            return index
    return min(len(first), len(second))
