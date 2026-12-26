"""Report the active Mooncake Store lookup layout from the connector worker."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Any
from urllib.parse import urlsplit

_logger = logging.getLogger(__name__)
_store_identity: tuple[str, str] | None = None


@lru_cache(maxsize=8)
def _warn_unavailable(reason: str) -> None:
    _logger.warning(
        "Mooncake Store layout unavailable: %s. Use a manual Router layout if needed.",
        reason,
    )


def _configured_identity() -> tuple[str, str] | None:
    if (
        not os.getenv("MOONCAKE_CONFIG_PATH")
        or os.getenv("MC_MS_AUTO_DISC", "0") != "0"
    ):
        return None
    from vllm.distributed.mooncake_store import MooncakeStoreConfig

    config = MooncakeStoreConfig.load_from_config()
    master = config.master_server_address
    address = urlsplit(f"//{master}")
    if (
        not address.hostname
        or not address.port
        or address.username is not None
        or address.password is not None
        or address.path
        or address.query
        or address.fragment
        or any(ch.isspace() for ch in master)
    ):
        return None
    return master, config.tenant_id


def capture_store_identity() -> None:
    """Read the same configuration as the connector during plugin startup."""
    global _store_identity
    try:
        _store_identity = _configured_identity()
    except (AttributeError, ImportError, OSError, TypeError, ValueError):
        _store_identity = None


def _store_connector(connector: Any) -> Any:
    if type(connector).__name__ == "MooncakeStoreConnector":
        return connector
    if type(connector).__name__ == "MultiConnector":
        children = connector.sub_connectors
        stores = [
            child
            for child in children
            if type(child).__name__ == "MooncakeStoreConnector"
        ]
        # vLLM uses the first child with a positive match, even if it is shorter.
        if len(stores) == 1 and stores[0] is children[0]:
            return stores[0]
    return None


def _worker_lookup_layout(
    _worker: Any,
) -> tuple[tuple[str, str], list[Any], bool, bool] | None:
    try:
        from vllm.distributed.kv_transfer import get_kv_transfer_group

        connector = _store_connector(get_kv_transfer_group())
        store = getattr(connector, "connector_worker", None)
        if store is None or store.lookup_server is None or store._capacity_only:
            return None
        if _store_identity is None or _store_identity != _configured_identity():
            _warn_unavailable(
                "the connector needs a stable MOONCAKE_CONFIG_PATH and MC_MS_AUTO_DISC=0"
            )
            return None
        # The connector has already expanded TP, PP and context-parallel shards.
        layout = [
            (
                db.chunk_size,
                [f"{prefix}@" for prefix in prefixes],
                group.kv_cache_spec.prefix_cacheable,
            )
            for db, prefixes, group in zip(
                store.token_dbs,
                store._lookup_key_prefixes,
                store._kv_cache_groups,
                strict=True,
            )
        ]
        # This worker loads a batch of independent objects by key. The Store
        # resolves a readable replica for each key, across RAM and disk.
        mixed = callable(
            getattr(getattr(store, "store", None), "batch_get_into_multi_buffers", None)
        )
        return _store_identity, layout, store.coord.enable_partial_hash_hits, mixed
    except Exception:
        # A failed rank reply can leave other replies in the executor queue.
        _warn_unavailable(
            "the vLLM connector could not report its runtime lookup layout"
        )
        _logger.debug("Could not read the rank's Mooncake Store layout", exc_info=True)
        return None


def _store_windows_match(engine: Any, groups: list[dict[str, Any]]) -> bool:
    # For multi-layer MTP, Store restores the re-prefill tail below the
    # local sliding window. Router currently applies one page rule to both.
    runtime_groups = engine.scheduler.kv_cache_config.kv_cache_groups
    for group, entry in zip(runtime_groups, groups, strict=True):
        window = entry["sliding_window"]
        if not entry["prefix_cacheable"] or window is None:
            continue
        reach = getattr(group, "sliding_window_reach", None)
        if reach is None:
            spec = getattr(group, "kv_cache_spec", None)
            reach = getattr(spec, "num_retained_tokens", None)
            if reach is None:
                # Before 0.33 only the additional replay tail was exposed.
                extra = getattr(spec, "extra_retained_tokens", None)
                if type(extra) is not int or extra < 0:
                    return False
                reach = window - 1 + extra
        block = entry["block_size"]
        pages = max(1, (window - 1 + block - 1) // block)
        if type(reach) is not int or not window - 1 <= reach <= pages * block:
            return False
    return True


def report_store_lookup(
    engine: Any, rank_layout: dict[str, Any]
) -> tuple[dict[str, Any] | None, bool]:
    try:
        connector = _store_connector(getattr(engine.scheduler, "connector", None))
        scheduler = getattr(connector, "connector_scheduler", None)
        if scheduler is None or not scheduler.enable_lookup:
            return None, False
        if not _store_windows_match(engine, rank_layout["groups"]):
            _warn_unavailable("Cannot match Store and local sliding-window pages")
            return None, False
        # This executor belongs to one DP engine. It must drain every model
        # worker reply before the next RPC. Only its lookup server reports.
        # The Router's HTTP probe has its own timeout.
        try:
            reports = [
                report
                for report in engine.collective_rpc(_worker_lookup_layout)
                if report is not None
            ]
        except Exception:
            _warn_unavailable("the Store lookup probe failed; it will be retried")
            _logger.debug("Could not probe Mooncake Store", exc_info=True)
            return None, True
        if len(reports) != 1:
            _warn_unavailable("expected one lookup server report per DP engine")
            return None, not reports
        (master, tenant), groups, partial, mixed = reports[0]
        if partial != rank_layout["partial_hash_hits"]:
            _warn_unavailable(
                "the connector and scheduler disagree on partial hash hits"
            )
            return None, False
        # The worker may already have a compact Store-only projection. Original
        # group IDs come from the scheduler and the rank's engine layout.
        group_ids = [
            group["group_idx"]
            for group in rank_layout["groups"]
            if group["prefix_cacheable"]
        ]
        if group_ids != list(getattr(scheduler, "_store_group_ids", group_ids)):
            _warn_unavailable("the connector and scheduler disagree on Store groups")
            return None, False
        groups = [
            {"group_idx": group_idx, "chunk_tokens": size, "object_prefixes": prefixes}
            for group_idx, (size, prefixes, _) in zip(
                group_ids, (entry for entry in groups if entry[2]), strict=True
            )
        ]
        if not groups:
            _warn_unavailable("the connector reported no cacheable Store groups")
            return None, False
        return {
            "data_master": master,
            "backend_id": master,
            "tenant_id": tenant,
            "allow_mixed_media": mixed,
            "groups": groups,
        }, False
    except Exception:
        _warn_unavailable("the Store lookup layout is incompatible with the scheduler")
        _logger.debug("Could not read the Mooncake Store lookup layout", exc_info=True)
        return None, False
