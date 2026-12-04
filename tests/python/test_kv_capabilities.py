"""Unit tests for the KV capabilities exporter (no vLLM/GPU needed)."""

import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.ready, pytest.mark.cpu]

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "py_src"))

from vllm_router.kv_capabilities import (  # noqa: E402
    _hash_block_size,
    build_capabilities,
    group_dict,
)


class _MambaConfig:
    def __init__(self, mode):
        self.cache_config = type("C", (), {"mamba_cache_mode": mode})()


class _Group:
    def __init__(
        self,
        *,
        kind="full_attention",
        block_size=16,
        prefix_cacheable=True,
        prefix_replay=0,
        sliding_window=None,
    ):
        self.block_size = block_size
        self.prefix_cacheable = prefix_cacheable
        self.prefix_replay_tokens = prefix_replay
        self.manager_config = type(
            "MC", (), {"params": type("P", (), {"sliding_window": sliding_window})()}
        )()
        self.distinct_specs = ()
        self.kind = kind


class _Spec:
    def __init__(self, tps=None, role=None):
        self.tokens_per_state = tps
        self.cache_role = role


def _patch_get_kind(monkeypatch, value):
    import vllm.v1.core.single_type_kv_cache_manager as mgr

    monkeypatch.setattr(
        mgr, "get_kv_cache_kind", lambda mc, s: type("K", (), {"value": value})()
    )


def test_mamba_requires_align_mode(monkeypatch):
    _patch_get_kind(monkeypatch, "mamba")
    group = _Group(kind="mamba", block_size=576)
    assert group_dict(_MambaConfig("none"), group, 0) is None
    assert group_dict(_MambaConfig("align"), group, 0)["mamba_cache_mode"] == "align"


def test_speculative_tail_drop_declaration():
    payload = build_capabilities(
        model="m",
        weight_version="default",
        hash_algorithm="sha256_cbor",
        hash_block_size=16,
        hash_lookahead_tokens=0,
        speculative_tokens=3,
        prefix_caching=True,
        full_hashes=True,
        ranks=[{"rank": 0, "publisher_topic": "t", "groups": []}],
    )
    assert payload["ranks"][0]["tail_drop_groups"] == []
    assert payload["ranks"][0]["partial_hash_hits"] is False


def test_mla_role_variants(monkeypatch):
    _patch_get_kind(monkeypatch, "mla_attention")
    group = _Group(kind="mla_attention", block_size=128)
    group.distinct_specs = (_Spec(tps=4, role="sparse"),)
    out = group_dict(_MambaConfig("align"), group, 0)
    assert out["tokens_per_state"] == "4"
    assert out["cache_role"] == "sparse"


def test_unknown_kind_refused(monkeypatch):
    _patch_get_kind(monkeypatch, "unknown")
    group = _Group(kind="unknown")
    assert group_dict(_MambaConfig("align"), group, 0) is None


def test_worker_summary_is_serializable(monkeypatch):
    import json

    from vllm_router.kv_capabilities import _worker_kv_groups_summary

    _patch_get_kind(monkeypatch, "full_attention")
    groups = [_Group(kind="full_attention")]
    monkeypatch.setattr(
        "vllm.v1.core.kv_cache_planning.get_global_kv_cache_groups",
        lambda config, layers: groups,
    )
    worker = type(
        "W",
        (),
        {
            "vllm_config": _MambaConfig("align"),
            "get_kv_cache_layer_configs": lambda self: {"l0": object()},
        },
    )()
    out = _worker_kv_groups_summary(worker)
    assert out is not None and out[0]["kind"] == "full_attention"
    # The result must survive the EngineCore msgpack channel.
    json.dumps(out)


def test_worker_summary_refuses_unknown_kind(monkeypatch):
    from vllm_router.kv_capabilities import _worker_kv_groups_summary

    _patch_get_kind(monkeypatch, "unknown")
    monkeypatch.setattr(
        "vllm.v1.core.kv_cache_planning.get_global_kv_cache_groups",
        lambda config, layers: [_Group(kind="unknown")],
    )
    worker = type(
        "W",
        (),
        {
            "vllm_config": _MambaConfig("align"),
            "get_kv_cache_layer_configs": lambda self: {"l0": object()},
        },
    )()
    assert _worker_kv_groups_summary(worker) is None


def _fake_client(results):
    class _Client:
        def collective_rpc(self, fn):
            return results

    return _Client()


def test_collect_groups_uniform_results():
    import asyncio

    from vllm_router.kv_capabilities import _collect_groups

    groups = [{"kind": "full_attention", "group_idx": 0}]
    assert (
        asyncio.run(_collect_groups(None, _fake_client([groups, list(groups)])))
        == groups
    )


def test_collect_groups_divergent_results_refused():
    import asyncio

    from vllm_router.kv_capabilities import _collect_groups

    a = [{"kind": "full_attention", "group_idx": 0}]
    b = [{"kind": "mamba", "group_idx": 0}]
    assert asyncio.run(_collect_groups(None, _fake_client([a, b]))) is None


def test_hash_block_size_single_group_uses_group_size():
    config = type("C", (), {"hash_block_size": None, "prefix_match_unit": None})()
    groups = [{"block_size": 576, "prefix_cacheable": True}]
    assert _hash_block_size(config, groups) == 576


def test_hash_block_size_hybrid_uses_prefix_match_unit_or_gcd():
    groups = [
        {"block_size": 16, "prefix_cacheable": True},
        {"block_size": 32, "prefix_cacheable": True},
    ]
    assert (
        _hash_block_size(
            type("C", (), {"hash_block_size": None, "prefix_match_unit": None})(),
            groups,
        )
        == 16
    )
    assert (
        _hash_block_size(
            type("C", (), {"hash_block_size": None, "prefix_match_unit": 32})(), groups
        )
        == 32
    )


def test_collect_groups_none_result_refused():
    import asyncio

    from vllm_router.kv_capabilities import _collect_groups

    assert asyncio.run(_collect_groups(None, _fake_client([[None]]))) is None
