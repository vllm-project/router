"""Report the active Mooncake Store lookup layout from the connector worker."""

from __future__ import annotations

import logging
import os
from typing import Any
from urllib.parse import urlsplit

_logger = logging.getLogger(__name__)
_store_identity: tuple[str, str] | None = None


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
        stores = [
            child
            for child in connector.sub_connectors
            if type(child).__name__ == "MooncakeStoreConnector"
        ]
        if len(stores) == 1:
            return stores[0]
    return None


def _worker_lookup_layout(
    _worker: Any,
) -> tuple[tuple[str, str], list[Any], bool] | None:
    try:
        from vllm.distributed.kv_transfer import get_kv_transfer_group

        connector = _store_connector(get_kv_transfer_group())
        store = getattr(connector, "connector_worker", None)
        if store is None or store.lookup_server is None or store._capacity_only:
            return None
        if _store_identity is None or _store_identity != _configured_identity():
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
        return _store_identity, layout, store.coord.enable_partial_hash_hits
    except Exception:
        # A failed rank reply can leave other replies in the executor queue.
        _logger.debug("Could not read the rank's Mooncake Store layout", exc_info=True)
        return None


def report_store_lookup(
    engine: Any, rank_layout: dict[str, Any]
) -> dict[str, Any] | None:
    try:
        connector = _store_connector(getattr(engine.scheduler, "connector", None))
        scheduler = getattr(connector, "connector_scheduler", None)
        if scheduler is None or not scheduler.enable_lookup:
            return None
        # The executor must drain every rank's reply before the next model RPC.
        # The Router's HTTP probe has its own timeout.
        reports = [
            report
            for report in engine.collective_rpc(_worker_lookup_layout)
            if report is not None
        ]
        if len(reports) != 1:
            return None
        (master, tenant), groups, partial = reports[0]
        if partial != rank_layout["partial_hash_hits"]:
            return None
        group_ids = getattr(
            scheduler, "_store_group_ids", range(len(rank_layout["groups"]))
        )
        groups = [
            {"group_idx": group_idx, "chunk_tokens": size, "object_prefixes": prefixes}
            for group_idx, (size, prefixes, cacheable) in zip(
                group_ids, groups, strict=True
            )
            if cacheable
        ]
        if not groups:
            return None
        return {
            "data_master": master,
            "backend_id": master,
            "tenant_id": tenant,
            "groups": groups,
        }
    except Exception:
        _logger.debug("Could not read the Mooncake Store lookup layout", exc_info=True)
        return None
