"""Report each vLLM EngineCore's runtime KV layout and event publisher."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
import logging
from typing import Any

from .mooncake import capture_store_identity, report_store_lookup

UTILITY_METHOD = "get_vllm_router_kv_capabilities"
_logger = logging.getLogger(__name__)
_MANAGER_KIND_MAP: dict[str, tuple[str, str]] = {
    "full_attention": ("full_attention", "FullAttentionSpec"),
    "mla_attention": ("mla_attention", "MLAAttentionSpec"),
    "sliding_window": ("sliding_window", "SlidingWindowSpec"),
    "sliding_window_mla": ("sliding_window_mla", "SlidingWindowMLASpec"),
    "mamba": ("mamba", "MambaSpec"),
    "scratch": ("scratch", "CircularBufferSpec"),
}


def _cache_role(spec: Any) -> str | None:
    if spec is None:
        return None
    for attr in ("cache_role", "sparse_role", "role"):
        role = getattr(spec, attr, None)
        if role is None:
            continue
        value = getattr(role, "value", role)
        text = str(value).lower()
        if text in ("sparse", "indexer"):
            return text
    return None


def _model_id(vllm_config: Any) -> str | None:
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return None
    served = getattr(model_config, "served_model_name", None)
    if served:
        names = list(served) if isinstance(served, (list, tuple)) else [served]
        for name in names:
            if name and str(name).strip():
                return str(name)
    model = getattr(model_config, "model", None)
    if model and str(model).strip():
        return str(model)
    return None


def init_kv_general_plugin() -> None:
    """Install one named layout utility without replacing engine methods."""
    from vllm.v1.engine.core import EngineCore

    capture_store_identity()
    if not hasattr(EngineCore, UTILITY_METHOD):
        setattr(EngineCore, UTILITY_METHOD, _engine_routing_report)


def _engine_routing_report(engine: Any) -> dict[str, Any] | None:
    publisher = engine.scheduler.get_kv_event_publisher_config()
    if publisher is None:
        return None
    try:
        layout = _engine_rank_capabilities(engine, publisher)
    except (AttributeError, ImportError, IndexError, KeyError, TypeError, ValueError):
        _logger.warning("Could not read the runtime KV layout", exc_info=True)
        layout = None
    return {"rank": engine.engine_index, "source": asdict(publisher), "layout": layout}


def _group_capability(
    metadata: dict[str, Any],
    spec: Any,
    *,
    circular_buffer: bool,
    cache_policy: Any = None,
    manager_mamba_align: bool = False,
) -> dict[str, Any] | None:
    kind_value = "scratch" if circular_buffer else metadata["kind"]
    mapped = _MANAGER_KIND_MAP.get(kind_value)
    if mapped is None:
        return None
    kind, spec_type = mapped
    policy = spec if cache_policy is None else cache_policy
    entry = {
        "group_idx": metadata["group_idx"],
        "kind": kind,
        "spec_type": spec_type,
        "block_size": metadata["block_size"],
        "sliding_window": metadata["sliding_window"],
        "prefix_cacheable": policy.prefix_cacheable
        and getattr(spec, "participates_in_prefix_caching", True),
        "prefix_replay_tokens": getattr(policy, "prefix_replay_tokens", 0),
    }
    if kind == "mamba":
        if (
            not manager_mamba_align
            and getattr(spec, "mamba_cache_mode", None) != "align"
        ):
            return None
        entry["mamba_cache_mode"] = "align"
    if kind == "mla_attention":
        role = _cache_role(spec)
        ratio = getattr(spec, "tokens_per_state", 1)
        if role is not None:
            entry["cache_role"] = role
        if role is not None or ratio != 1:
            ratio_text = str(ratio)
            if not ratio_text.isdecimal() or int(ratio_text) == 0:
                return None
            entry["tokens_per_state"] = ratio_text
    if kind == "scratch":
        if not circular_buffer or getattr(spec, "tokens_per_state", 1) != 1:
            return None
        entry["tokens_per_state"] = "1"
    return entry


def _runtime_group_capability(
    metadata: dict[str, Any], group: Any
) -> dict[str, Any] | None:
    spec = getattr(group, "kv_cache_spec", None)
    if spec is not None:
        from vllm.v1.kv_cache_interface import CircularBufferSpec

        if getattr(spec, "kv_cache_specs", None) is not None:
            # A retained uniform wrapper does not prove a single effective spec.
            return None
        return _group_capability(
            metadata, spec, circular_buffer=isinstance(spec, CircularBufferSpec)
        )

    from vllm.v1.core.single_type_kv_cache_manager import (
        CircularBufferManager,
        MambaManager,
    )

    is_ring = issubclass(group.manager_cls, CircularBufferManager)
    # The manager-owned Mamba policy publishes aligned checkpoints when enabled.
    mamba_align = (
        issubclass(group.manager_cls, MambaManager)
        and group.manager_config.params.enable_prefix_caching is True
    )
    entries = []
    for spec in group.distinct_specs:
        entry = _group_capability(
            metadata,
            spec,
            circular_buffer=is_ring,
            cache_policy=group,
            manager_mamba_align=mamba_align,
        )
        if entry is None:
            return None
        entries.append(entry)
    if not entries:
        return None
    first = entries[0]
    if all(entry == first for entry in entries[1:]):
        return first

    # A shared MLA group with uncompressed sparse KV observes the compressed
    # indexer's resume boundary when both specs use the same cache policy.
    if len(entries) != 2 or first["kind"] != "mla_attention":
        return None
    by_role = {entry.get("cache_role"): entry for entry in entries}
    indexer = by_role.get("indexer")
    sparse = by_role.get("sparse")
    if indexer is None or sparse is None or sparse["tokens_per_state"] != "1":
        return None
    ratio = indexer["tokens_per_state"]
    if dict(sparse, cache_role="indexer", tokens_per_state=ratio) != indexer:
        return None
    return indexer


def _tail_drop_groups(
    scheduler: Any, coordinator: Any, groups: list[dict[str, Any]], config: Any
) -> list[int] | None:
    lookahead = getattr(scheduler, "num_hash_lookahead_tokens", None)
    if not scheduler.num_spec_tokens:
        return None if lookahead else []
    if not lookahead and getattr(coordinator, "skips_eagle_block_drop", False):
        return []
    use_eagle_block_drop = getattr(scheduler, "use_eagle_block_drop", None)
    if use_eagle_block_drop is None and not hasattr(scheduler, "use_eagle_block_drop"):
        # vLLM 0.35+ bounds reuse by hash lookahead without dropping an
        # extra block. Require the new scheduler and cache pool to agree.
        pool = getattr(coordinator, "block_pool", None)
        if (
            getattr(config, "num_scheduled_spec_tokens", None)
            == scheduler.num_spec_tokens
            and lookahead is not None
            and getattr(pool, "num_hash_lookahead_tokens", None) == lookahead
            and not hasattr(coordinator, "drop_eagle_group_ids")
        ):
            return []
        return None
    if use_eagle_block_drop is False:
        return []
    if use_eagle_block_drop is not True or lookahead:
        return None
    # Ascend can merge and filter groups before cache lookup. The model's
    # raw EAGLE group IDs do not describe the effective tail drop.
    lookup_groups = getattr(coordinator, "attention_groups", None)
    if lookup_groups is None:
        return None
    return sorted(
        {
            index
            for group in lookup_groups
            if group.use_eagle
            for index in group.group_ids
            if groups[index]["kind"] != "mamba"
        }
    )


def _cache_group_metadata(engine: Any) -> list[dict[str, Any]]:
    read_metadata = getattr(engine, "get_kv_cache_group_metadata", None)
    if read_metadata is not None:
        return read_metadata()

    from vllm.v1.kv_cache_interface import get_kv_cache_spec_kind

    scheduler = engine.scheduler
    coordinator = scheduler.kv_cache_manager.coordinator
    return [
        {
            "group_idx": index,
            "kind": get_kv_cache_spec_kind(group.kv_cache_spec).value,
            "block_size": manager.block_size,
            "sliding_window": getattr(group.kv_cache_spec, "sliding_window", None),
        }
        for index, (group, manager) in enumerate(
            zip(
                scheduler.kv_cache_config.kv_cache_groups,
                coordinator.single_type_managers,
                strict=True,
            )
        )
    ]


def _needs_extra_sliding_pages(group: Any, entry: dict[str, Any]) -> bool:
    window = entry["sliding_window"]
    if not entry["prefix_cacheable"] or window is None:
        return False
    reach = getattr(group, "sliding_window_reach", None)
    if reach is None:
        spec = group.kv_cache_spec
        reach = getattr(spec, "num_retained_tokens", None)
        if reach is None:
            # Before 0.33 only the additional replay tail was exposed.
            reach = window - 1 + spec.extra_retained_tokens
    if type(reach) is not int or reach < window - 1:
        raise ValueError("Invalid sliding-window reach")
    block = entry["block_size"]
    pages = max(1, (window - 1 + block - 1) // block)
    return reach > pages * block


def _engine_rank_capabilities(engine: Any, publisher: Any) -> dict[str, Any] | None:
    from vllm import envs
    from vllm.v1.core.kv_cache_utils import NONE_HASH

    config = engine.vllm_config
    scheduler = engine.scheduler
    cache = config.cache_config
    model = _model_id(config)
    if (
        not model
        or not cache.enable_prefix_caching
        or cache.prefix_caching_hash_algo != "sha256_cbor"
        or envs.VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES
        or config.lora_config is not None
        or publisher is None
        or not publisher.topic
    ):
        return None

    groups = []
    extra_sliding_pages = False
    for metadata, group in zip(
        _cache_group_metadata(engine),
        scheduler.kv_cache_config.kv_cache_groups,
        strict=True,
    ):
        entry = _runtime_group_capability(metadata, group)
        if entry is None:
            return None
        extra_sliding_pages |= _needs_extra_sliding_pages(group, entry)
        groups.append(entry)

    read_policy = getattr(scheduler, "get_prefix_cache_policy", None)
    if extra_sliding_pages:
        from vllm import __version__

        # Events carry the original window. Only these releases are known to
        # require the extra replay pages in Store but not for local hits.
        if read_policy is not None or __version__ not in ("0.35.0", "0.36.0"):
            return None
    if read_policy is not None:
        policy = read_policy()
        if policy is None:
            return None
        hash_block_size = policy.hash_block_size
        partial_hash_hits = policy.enable_partial_hash_hits
        hash_lookahead_tokens = policy.num_hash_lookahead_tokens
        speculative_tokens = policy.num_scheduled_spec_tokens
        if speculative_tokens != config.num_scheduled_spec_tokens:
            return None
        # The public policy bounds reuse by lookahead with no extra block drop.
        tail_drop_groups: list[int] | None = []
    else:
        # Older vLLM releases expose only the individual runtime components.
        coordinator = scheduler.kv_cache_manager.coordinator
        tail_drop_groups = _tail_drop_groups(scheduler, coordinator, groups, config)
        hash_block_size = scheduler.hash_block_size
        partial_hash_hits = getattr(coordinator, "enable_partial_hash_hits", False)
        hash_lookahead_tokens = getattr(scheduler, "num_hash_lookahead_tokens", 0)
        speculative_tokens = scheduler.num_spec_tokens
        legacy_lookahead = getattr(scheduler, "hash_lookahead_tokens", 0)
        if legacy_lookahead not in (0, hash_lookahead_tokens):
            return None
    if (
        not groups
        or tail_drop_groups is None
        or type(hash_block_size) is not int
        or hash_block_size <= 0
        or type(partial_hash_hits) is not bool
        or type(speculative_tokens) is not int
        or speculative_tokens < 0
        or type(hash_lookahead_tokens) is not int
        or hash_lookahead_tokens < 0
        or hash_lookahead_tokens != getattr(config, "num_hash_lookahead_tokens", 0)
        or (hash_lookahead_tokens and not speculative_tokens)
        or not isinstance(NONE_HASH, bytes)
        or len(NONE_HASH) != 32
    ):
        return None
    report = {
        # Same ID as the EngineCore ready response and /kv_event_sources.
        "rank": engine.engine_index,
        "model": model,
        "weight_version": "default",
        "publisher_topic": publisher.topic,
        "instance_topic": True,
        "hash_algorithm": cache.prefix_caching_hash_algo,
        "root_hash": NONE_HASH.hex(),
        "hash_block_size": hash_block_size,
        "full_hashes": True,
        "prefix_caching": True,
        "partial_hash_hits": partial_hash_hits,
        "hash_lookahead_tokens": hash_lookahead_tokens,
        "speculative_tokens": speculative_tokens,
        "tail_drop_groups": tail_drop_groups,
        "declared_groups": len(groups),
        "groups": groups,
    }
    transfer = getattr(config, "kv_transfer_config", None)
    connector_name = getattr(transfer, "kv_connector", None)
    connector = getattr(scheduler, "connector", None)
    connector_scheduler = getattr(connector, "connector_scheduler", None)
    if connector_name in (
        "MooncakeHybridConnector",
        "MooncakeConnectorV2",
    ):
        truncates_prompt = getattr(connector_scheduler, "need_truncate", None)
        if isinstance(truncates_prompt, bool):
            report["prefill_truncates_prompt"] = truncates_prompt
    elif connector_name in ("NixlConnector", "NixlPullConnector", "NixlPushConnector"):
        read_backoff = getattr(connector_scheduler, "_prefill_backoff", None)
        if callable(read_backoff):
            min_tokens = read_backoff()
            if type(min_tokens) is not int or not 0 <= min_tokens <= 2**32 - 1:
                return None
            alignment = None
            if hasattr(connector_scheduler, "_num_prefill_backoff_tokens"):
                checkpoint_backoff = getattr(
                    connector_scheduler, "_mamba_checkpoint_backoff", None
                )
                if type(checkpoint_backoff) is not bool:
                    return None
                if checkpoint_backoff:
                    alignment = scheduler.kv_cache_manager.state_checkpoint_alignment
            if alignment is not None and (
                type(alignment) is not int or not 1 <= alignment <= 2**32 - 1
            ):
                _logger.warning(
                    "Invalid NIXL checkpoint alignment for rank %s: expected a positive u32",
                    engine.engine_index,
                )
                return None
            report["prefill_backoff"] = {
                "min_tokens": min_tokens,
                "checkpoint_alignment_tokens": alignment,
            }
    if extra_sliding_pages:
        return report
    store, retry_store = report_store_lookup(engine, report)
    if retry_store:
        report["mooncake_store_probe_pending"] = True
    if store is not None:
        report["mooncake_store"] = store
    return report


async def _call_rank_utilities(core: Any, method: str) -> list[Any]:
    call_all = getattr(core, "call_utility_all_async", None)
    if call_all is not None:
        return await call_all(method)
    # vLLM 0.30/0.31 lack call_utility_all_async; query individual ranks.
    return await asyncio.gather(
        *(
            core._call_utility_async(method, engine=engine)
            for engine in core.core_engines
        )
    )


async def collect_rank_reports(
    engine_client: Any,
) -> dict[int, dict[str, Any]] | None:
    reports = await _call_rank_utilities(engine_client.engine_core, UTILITY_METHOD)
    by_rank = {}
    for report in reports:
        if not isinstance(report, dict):
            return None
        rank = report.get("rank")
        event_source = report.get("source")
        if (
            type(rank) is not int
            or rank < 0
            or rank in by_rank
            or not isinstance(event_source, dict)
            or not publisher_topic(event_source)
        ):
            return None
        by_rank[rank] = report
    return by_rank


def publisher_topic(source: Any) -> str | None:
    if isinstance(source, dict):
        return source.get("topic")
    return getattr(source, "topic", None)
