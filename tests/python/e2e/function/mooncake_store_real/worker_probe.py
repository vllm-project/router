"""Read native vLLM 0.30 Store metadata for the operator layout fixture."""


class StoreLayoutProbe:
    """A read-only worker extension, called through the dev-only RPC endpoint."""

    def mooncake_store_layout(self):
        from vllm.distributed.kv_transfer import get_kv_transfer_group
        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker import (
            MooncakeStoreConfig,
        )

        connector = get_kv_transfer_group()
        assert type(connector).__name__ == "MooncakeStoreConnector", type(connector)
        worker = connector.connector_worker
        assert worker is not None and worker.lookup_server is not None
        config = MooncakeStoreConfig.load_from_config()
        groups = []
        for db, prefixes, group in zip(
            worker.token_dbs,
            worker._lookup_key_prefixes,
            worker._kv_cache_groups,
            strict=True,
        ):
            if group.kv_cache_spec.prefix_cacheable:
                groups.append(
                    {
                        "group_idx": db.metadata.group_id,
                        "chunk_tokens": db.block_size,
                        "object_prefixes": [prefix + "@" for prefix in prefixes],
                    }
                )
        return {
            "partial_hash_hits": worker.coord.enable_partial_hash_hits,
            "access": {
                "data_master": config.master_server_address,
                "backend_id": config.master_server_address,
                "tenant_id": config.tenant_id,
                "allow_mixed_media": False,
                "groups": groups,
            },
        }
