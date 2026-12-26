"""KV capability export from live EngineCore cache layouts."""

import sys
from dataclasses import make_dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import msgpack
import pytest
from fastapi import FastAPI

from vllm_router.worker_kv_layout import engine_layout, mooncake
from vllm_router.worker_kv_layout.engine_layout import init_kv_general_plugin
from vllm_router.worker_kv_layout.http_endpoint import make_kv_capabilities_plugin

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


def test_general_plugin_registers_named_utility_once(monkeypatch):
    class EngineCore:
        pass

    monkeypatch.setitem(
        sys.modules, "vllm.v1.engine.core", SimpleNamespace(EngineCore=EngineCore)
    )
    init_kv_general_plugin()
    utility = EngineCore.get_vllm_router_kv_capabilities
    assert callable(utility)
    init_kv_general_plugin()
    assert EngineCore.get_vllm_router_kv_capabilities is utility


@pytest.fixture
def runtime_engine(monkeypatch):
    class CircularBufferSpec(SimpleNamespace):
        pass

    root_hash = bytes(range(32))
    modules = {
        "vllm": SimpleNamespace(
            envs=SimpleNamespace(VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=False)
        ),
        "vllm.v1.core.kv_cache_utils": SimpleNamespace(NONE_HASH=root_hash),
        "vllm.v1.kv_cache_interface": SimpleNamespace(
            CircularBufferSpec=CircularBufferSpec
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    specs = [
        SimpleNamespace(
            prefix_cacheable=True,
            prefix_replay_tokens=0,
            tokens_per_state=4,
            cache_role="sparse",
        ),
        CircularBufferSpec(
            prefix_cacheable=False, prefix_replay_tokens=0, tokens_per_state=1
        ),
        SimpleNamespace(
            prefix_cacheable=False, prefix_replay_tokens=128, extra_retained_tokens=0
        ),
    ]
    # 0.32 reports an unknown kind for the concrete circular-buffer spec.
    metadata = [
        {
            "group_idx": 0,
            "kind": "mla_attention",
            "block_size": 128,
            "sliding_window": None,
        },
        {"group_idx": 1, "kind": "unknown", "block_size": 32, "sliding_window": None},
        {
            "group_idx": 2,
            "kind": "sliding_window_mla",
            "block_size": 128,
            "sliding_window": 128,
        },
    ]
    coordinator = SimpleNamespace(
        enable_partial_hash_hits=True,
        skips_eagle_block_drop=True,
        eagle_group_ids={2},
    )
    publisher = make_dataclass("Events", [("topic", str)])(topic="boot-a-rank-2")
    return SimpleNamespace(
        engine_index=2,
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_rank=0),
            model_config=SimpleNamespace(model="dsv4.1"),
            cache_config=SimpleNamespace(
                enable_prefix_caching=True, prefix_caching_hash_algo="sha256_cbor"
            ),
            kv_transfer_config=SimpleNamespace(kv_connector=None),
            lora_config=None,
        ),
        scheduler=SimpleNamespace(
            get_kv_event_publisher_config=lambda: publisher,
            kv_cache_config=SimpleNamespace(
                kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec) for spec in specs]
            ),
            kv_cache_manager=SimpleNamespace(coordinator=coordinator),
            connector=SimpleNamespace(connector_scheduler=SimpleNamespace()),
            hash_block_size=32,
            num_spec_tokens=3,
            num_prefill_lookahead=3,
        ),
        get_kv_cache_group_metadata=lambda: metadata,
    )


@pytest.mark.parametrize(
    "connector_order", ["standalone", "store-first", "store-second", "duplicate"]
)
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.asyncio
async def test_engine_reports_the_active_mooncake_lookup_keys(
    runtime_engine, monkeypatch, connector_order, compact
):
    class MooncakeStoreConnector(SimpleNamespace):
        pass

    class MultiConnector(SimpleNamespace):
        pass

    engine = runtime_engine
    groups = engine.scheduler.kv_cache_config.kv_cache_groups
    groups[2].kv_cache_spec.prefix_cacheable = True
    group_ids = [0, 2]
    worker_group_ids = group_ids if compact else range(len(groups))
    prefixes = (
        ("release@model@shard:0", "release@model@shard:1"),
        (),
        ("release@model@state",),
    )
    store = SimpleNamespace(
        lookup_server=object(),
        _capacity_only=False,
        store=SimpleNamespace(batch_get_into_multi_buffers=Mock()),
        token_dbs=[SimpleNamespace(chunk_size=32) for _ in worker_group_ids],
        _lookup_key_prefixes=[prefixes[i] for i in worker_group_ids],
        _kv_cache_groups=[groups[i] for i in worker_group_ids],
        coord=SimpleNamespace(enable_partial_hash_hits=True),
    )
    connector = MooncakeStoreConnector(
        connector_scheduler=SimpleNamespace(
            enable_lookup=True, _store_group_ids=group_ids
        ),
        connector_worker=store,
    )
    children = {
        "store-first": [connector, SimpleNamespace()],
        "store-second": [SimpleNamespace(), connector],
        "duplicate": [connector, connector],
    }
    engine.scheduler.connector = (
        connector
        if connector_order == "standalone"
        else MultiConnector(sub_connectors=children[connector_order])
    )
    engine.collective_rpc = Mock(side_effect=lambda callback: [None, callback(None)])
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.kv_transfer",
        SimpleNamespace(get_kv_transfer_group=lambda: engine.scheduler.connector),
    )
    identity = ("store.example:50051", "tenant-a")
    monkeypatch.setattr(mooncake, "_store_identity", identity)
    monkeypatch.setattr(mooncake, "_configured_identity", lambda: identity)
    publisher = engine.scheduler.get_kv_event_publisher_config()

    report = engine_layout._engine_rank_capabilities(engine, publisher)
    if connector_order in ("store-second", "duplicate"):
        assert "mooncake_store" not in report
        engine.collective_rpc.assert_not_called()
        return
    assert report["mooncake_store"] == {
        "data_master": "store.example:50051",
        "backend_id": "store.example:50051",
        "tenant_id": "tenant-a",
        "allow_mixed_media": True,
        "groups": [
            {
                "group_idx": 0,
                "chunk_tokens": 32,
                "object_prefixes": ["release@model@shard:0@", "release@model@shard:1@"],
            },
            {
                "group_idx": 2,
                "chunk_tokens": 32,
                "object_prefixes": ["release@model@state@"],
            },
        ],
    }
    assert msgpack.unpackb(msgpack.packb(report, strict_types=True)) == report
    load = store.store.batch_get_into_multi_buffers
    store.store.batch_get_into_multi_buffers = None
    assert not engine_layout._engine_rank_capabilities(engine, publisher)[
        "mooncake_store"
    ]["allow_mixed_media"]
    store.store.batch_get_into_multi_buffers = load
    connector.connector_scheduler._store_group_ids = [0, 1]
    assert "mooncake_store" not in engine_layout._engine_rank_capabilities(
        engine, publisher
    )
    connector.connector_scheduler._store_group_ids = group_ids

    # DP fans out to EngineCores; each reply still has one active lookup server.
    reports = [
        dict(
            engine_layout._engine_rank_capabilities(engine, publisher),
            rank=rank,
            source={"topic": f"kv@{rank}"},
        )
        for rank in (0, 1)
    ]
    call_all = AsyncMock(return_value=reports)
    client = SimpleNamespace(
        engine_core=SimpleNamespace(call_utility_all_async=call_all)
    )
    assert await engine_layout.collect_rank_reports(client) == dict(enumerate(reports))
    assert all(r["mooncake_store"] == report["mooncake_store"] for r in reports)

    connector.connector_scheduler.enable_lookup = False
    assert "mooncake_store" not in engine_layout._engine_rank_capabilities(
        engine, publisher
    )
    connector.connector_scheduler.enable_lookup = True
    monkeypatch.setattr(
        mooncake, "_configured_identity", lambda: ("other:50051", "tenant-a")
    )
    assert "mooncake_store" not in engine_layout._engine_rank_capabilities(
        engine, publisher
    )

    def missing_config():
        raise FileNotFoundError("the Store config was removed")

    monkeypatch.setattr(mooncake, "_configured_identity", missing_config)
    assert mooncake._worker_lookup_layout(None) is None


@pytest.mark.parametrize(
    "connector_name",
    ["MooncakeHybridConnector", "MooncakeConnectorV2", "NixlConnector"],
)
@pytest.mark.parametrize("truncates_prompt", [None, False, True])
@pytest.mark.parametrize("hash_lookahead", [0, 1])
def test_engine_exports_prefill_runtime_layout(
    runtime_engine, connector_name, truncates_prompt, hash_lookahead
):
    engine = runtime_engine
    engine.vllm_config.kv_transfer_config.kv_connector = connector_name
    engine.vllm_config.num_hash_lookahead_tokens = hash_lookahead
    engine.scheduler.num_hash_lookahead_tokens = hash_lookahead
    engine.scheduler.use_eagle_block_drop = not hash_lookahead
    engine.scheduler.connector.connector_scheduler.need_truncate = truncates_prompt
    if connector_name == "NixlConnector" and truncates_prompt is not None:
        connector_scheduler = SimpleNamespace(
            _prefill_backoff=lambda: int(truncates_prompt),
        )
        if not hash_lookahead:
            connector_scheduler._num_prefill_backoff_tokens = lambda length: (
                length - 128
            )
            connector_scheduler._mamba_checkpoint_backoff = truncates_prompt
        engine.scheduler.connector.connector_scheduler = connector_scheduler
        engine.scheduler.kv_cache_manager.state_checkpoint_alignment = 128
    report = engine_layout._engine_rank_capabilities(
        engine, engine.scheduler.get_kv_event_publisher_config()
    )
    assert report is not None
    assert msgpack.unpackb(msgpack.packb(report, strict_types=True)) == report
    assert report["rank"] == 2
    assert report["publisher_topic"] == "boot-a-rank-2"
    assert report["root_hash"] == bytes(range(32)).hex()
    assert report["hash_block_size"] == 32
    assert report["hash_lookahead_tokens"] == hash_lookahead
    assert report["speculative_tokens"] == 3
    assert report["tail_drop_groups"] == []
    assert report["partial_hash_hits"] is True
    if connector_name == "NixlConnector":
        assert "prefill_truncates_prompt" not in report
        if truncates_prompt is None:
            assert "prefill_backoff" not in report
        else:
            assert report["prefill_backoff"] == {
                "min_tokens": int(truncates_prompt),
                "checkpoint_alignment_tokens": (
                    128 if truncates_prompt and not hash_lookahead else None
                ),
            }
    elif truncates_prompt is None:
        assert "prefill_truncates_prompt" not in report
    else:
        assert report["prefill_truncates_prompt"] is truncates_prompt
    assert report["declared_groups"] == 3
    compressed, scratch, bounded = report["groups"]
    assert (
        compressed["kind"],
        compressed["block_size"],
        compressed["tokens_per_state"],
        compressed["cache_role"],
    ) == ("mla_attention", 128, "4", "sparse")
    assert (scratch["kind"], scratch["block_size"], scratch["prefix_cacheable"]) == (
        "scratch",
        32,
        False,
    )
    assert (
        bounded["kind"],
        bounded["prefix_cacheable"],
        bounded["prefix_replay_tokens"],
        bounded["sliding_window"],
    ) == ("sliding_window_mla", False, 128, 128)


@pytest.mark.parametrize(
    ("omit_metadata", "backoff"),
    [
        (True, 1),
        (False, None),
        (False, -1),
        (False, 1.5),
        (False, "3"),
        (False, True),
        (False, 2**32),
    ],
)
def test_invalid_runtime_layout_preserves_the_publisher(
    runtime_engine, omit_metadata, backoff
):
    engine = runtime_engine
    engine.vllm_config.kv_transfer_config.kv_connector = "NixlConnector"
    engine.scheduler.connector.connector_scheduler._prefill_backoff = lambda: backoff
    if omit_metadata:
        del engine.get_kv_cache_group_metadata()[0]["block_size"]
    assert engine_layout._engine_routing_report(engine) == {
        "rank": 2,
        "source": {"topic": "boot-a-rank-2"},
        "layout": None,
    }


@pytest.mark.parametrize(
    ("alignment", "accepted"),
    [(None, True), (128, True), (0, False), (-1, False), (2**32, False), (True, False)],
)
def test_nixl_checkpoint_alignment(runtime_engine, alignment, accepted):
    engine = runtime_engine
    engine.vllm_config.kv_transfer_config.kv_connector = "NixlConnector"
    engine.scheduler.connector.connector_scheduler = SimpleNamespace(
        _prefill_backoff=lambda: 1,
        _num_prefill_backoff_tokens=lambda length: length - 128,
        _mamba_checkpoint_backoff=True,
    )
    engine.scheduler.kv_cache_manager.state_checkpoint_alignment = alignment

    report = engine_layout._engine_routing_report(engine)
    assert report["source"] == {"topic": "boot-a-rank-2"}
    if accepted:
        assert report["layout"]["prefill_backoff"] == {
            "min_tokens": 1,
            "checkpoint_alignment_tokens": alignment,
        }
    else:
        assert report["layout"] is None


def test_manager_owned_groups_use_runtime_policy(monkeypatch):
    class CircularBufferManager:
        pass

    class MambaManager:
        pass

    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.core.single_type_kv_cache_manager",
        SimpleNamespace(
            CircularBufferManager=CircularBufferManager, MambaManager=MambaManager
        ),
    )
    metadata = {
        "group_idx": 0,
        "kind": "unknown",
        "block_size": 4,
        "sliding_window": None,
    }
    ring = SimpleNamespace(
        manager_cls=CircularBufferManager,
        distinct_specs=(SimpleNamespace(tokens_per_state=1),),
        prefix_cacheable=False,
        prefix_replay_tokens=0,
    )
    entry = engine_layout._runtime_group_capability(metadata, ring)
    assert entry["kind"] == "scratch" and entry["prefix_cacheable"] is False

    metadata = dict(metadata, kind="mamba", block_size=640)
    state = SimpleNamespace(
        manager_cls=MambaManager,
        manager_config=SimpleNamespace(
            params=SimpleNamespace(enable_prefix_caching=True)
        ),
        distinct_specs=(SimpleNamespace(),),
        prefix_cacheable=True,
        prefix_replay_tokens=0,
    )
    entry = engine_layout._runtime_group_capability(metadata, state)
    assert entry["mamba_cache_mode"] == "align" and entry["prefix_cacheable"] is True

    metadata = dict(metadata, kind="mla_attention")
    state.distinct_specs = (
        SimpleNamespace(tokens_per_state=1),
        SimpleNamespace(tokens_per_state=4),
    )
    assert engine_layout._runtime_group_capability(metadata, state) is None

    # NVIDIA HY4 Flash stores the sparse KV pages and compressed indexer in one group.
    metadata = dict(metadata, block_size=256)
    sparse = SimpleNamespace(cache_role="sparse", tokens_per_state=1)
    indexer = SimpleNamespace(cache_role="indexer", tokens_per_state=4)
    mla = SimpleNamespace(
        manager_cls=type("FullAttentionManager", (), {}),
        distinct_specs=(sparse, indexer),
        prefix_cacheable=True,
        prefix_replay_tokens=0,
    )
    entry = engine_layout._runtime_group_capability(metadata, mla)
    assert (entry["cache_role"], entry["tokens_per_state"]) == ("indexer", "4")
    sparse.participates_in_prefix_caching = False
    assert engine_layout._runtime_group_capability(metadata, mla) is None


def test_decode_tail_drop_uses_the_effective_lookup_groups():
    # Group 0 opts out of lookup; groups 2 and 3 share the lookup batch
    # and therefore both drop, even though only group 2 belongs to EAGLE.
    coordinator = SimpleNamespace(
        skips_eagle_block_drop=False,
        eagle_group_ids={0, 2},
        attention_groups=[
            SimpleNamespace(group_ids=[1], use_eagle=False),
            SimpleNamespace(group_ids=[2, 3], use_eagle=True),
        ],
    )
    scheduler = SimpleNamespace(num_spec_tokens=3, use_eagle_block_drop=True)
    groups = [
        {"kind": "sliding_window_mla"},
        *[{"kind": "mla_attention"} for _ in range(3)],
    ]
    dropped = engine_layout._tail_drop_groups(scheduler, coordinator, groups, None)
    assert dropped == [2, 3]


def test_unknown_speculative_tail_policy_requires_runtime_evidence():
    scheduler = SimpleNamespace(num_spec_tokens=5)
    coordinator = SimpleNamespace()
    assert engine_layout._tail_drop_groups(scheduler, coordinator, [], None) is None
    coordinator = SimpleNamespace(skips_eagle_block_drop=True)
    assert engine_layout._tail_drop_groups(scheduler, coordinator, [], None) == []


def test_public_prefix_cache_policy_needs_no_scheduler_internals(runtime_engine):
    engine = runtime_engine
    scheduler = engine.scheduler
    engine.vllm_config.num_scheduled_spec_tokens = 3
    engine.vllm_config.num_hash_lookahead_tokens = 1
    policy = SimpleNamespace(
        hash_block_size=16,
        enable_partial_hash_hits=True,
        num_scheduled_spec_tokens=3,
        num_hash_lookahead_tokens=1,
    )
    scheduler.get_prefix_cache_policy = lambda: policy
    del scheduler.kv_cache_manager, scheduler.num_spec_tokens, scheduler.hash_block_size

    rank = engine_layout._engine_routing_report(engine)["layout"]
    assert rank["hash_block_size"] == 16
    assert rank["partial_hash_hits"] is True
    assert rank["speculative_tokens"] == 3
    assert rank["hash_lookahead_tokens"] == 1
    assert rank["tail_drop_groups"] == []

    policy.num_scheduled_spec_tokens = 2
    assert engine_layout._engine_routing_report(engine)["layout"] is None
    policy.num_scheduled_spec_tokens = 3
    policy.num_hash_lookahead_tokens = 0
    assert engine_layout._engine_routing_report(engine)["layout"] is None


def test_unsupported_public_policy_does_not_guess_from_legacy_fields(runtime_engine):
    assert engine_layout._engine_routing_report(runtime_engine)["layout"] is not None
    runtime_engine.scheduler.get_prefix_cache_policy = lambda: None
    assert engine_layout._engine_routing_report(runtime_engine)["layout"] is None


@pytest.mark.parametrize("lookahead", [0, 2])
@pytest.mark.asyncio
async def test_speculative_layout_without_legacy_eagle_flag(
    runtime_engine, monkeypatch, lookahead
):
    engine = runtime_engine
    scheduler = engine.scheduler
    engine.vllm_config.num_scheduled_spec_tokens = scheduler.num_spec_tokens
    engine.vllm_config.num_hash_lookahead_tokens = lookahead
    scheduler.num_hash_lookahead_tokens = lookahead
    pool = SimpleNamespace(num_hash_lookahead_tokens=lookahead)
    scheduler.kv_cache_manager.coordinator = SimpleNamespace(block_pool=pool)

    layout = engine_layout._engine_routing_report(engine)["layout"]
    assert layout is not None
    response = await fetch_capabilities(monkeypatch, [engine.engine_index], [layout])
    assert response.status_code == 200
    rank = response.json()["ranks"][0]
    assert rank["speculative_tokens"] == 3
    assert rank["hash_lookahead_tokens"] == lookahead
    assert rank["tail_drop_groups"] == []

    pool.num_hash_lookahead_tokens += 1
    assert engine_layout._engine_routing_report(engine)["layout"] is None


def test_speculative_layout_rejects_ambiguous_tail_policies(runtime_engine):
    scheduler = runtime_engine.scheduler
    config = SimpleNamespace(num_scheduled_spec_tokens=3)
    scheduler.num_hash_lookahead_tokens = 1
    pool = SimpleNamespace(num_hash_lookahead_tokens=1)
    coordinator = SimpleNamespace(block_pool=pool)
    tail_drop = engine_layout._tail_drop_groups
    coordinator.drop_eagle_group_ids = {0}
    assert tail_drop(scheduler, coordinator, [], config) is None
    del coordinator.drop_eagle_group_ids
    config.num_scheduled_spec_tokens = 2
    assert tail_drop(scheduler, coordinator, [], config) is None
    config.num_scheduled_spec_tokens = 3
    scheduler.use_eagle_block_drop = True
    coordinator.skips_eagle_block_drop = True
    assert tail_drop(scheduler, coordinator, [], config) is None
    scheduler.use_eagle_block_drop = False
    scheduler.num_spec_tokens = 0
    assert tail_drop(scheduler, coordinator, [], config) is None


def rank_report(rank, block_size):
    return {
        "rank": rank,
        "publisher_topic": f"boot-a-rank-{rank}",
        "model": "model",
        "weight_version": "default",
        "hash_algorithm": "sha256_cbor",
        "root_hash": bytes(range(32)).hex(),
        "hash_block_size": block_size,
        "full_hashes": True,
        "instance_topic": True,
        "prefix_caching": True,
        "partial_hash_hits": False,
        "hash_lookahead_tokens": 0,
        "speculative_tokens": 0,
        "declared_groups": 1,
        "groups": [
            {
                "group_idx": 0,
                "kind": "full_attention",
                "spec_type": "FullAttentionSpec",
                "block_size": block_size,
                "prefix_cacheable": True,
                "prefix_replay_tokens": 0,
            }
        ],
    }


def worker_report(layout):
    rank = layout["rank"]
    return {
        "rank": rank,
        "source": {"topic": f"boot-a-rank-{rank}"},
        "layout": layout,
    }


def _capabilities_client(engine_client, *, builtin_sources=False):
    app = FastAPI()
    app.state.engine_client = engine_client
    if builtin_sources:

        @app.get("/kv_event_sources")
        async def existing_event_sources():
            return {"builtin": True}

    make_kv_capabilities_plugin().attach_router(app)
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://worker"
    )


@pytest.mark.parametrize("version", ["0.35.0", "0.36.0"])
@pytest.mark.parametrize(("extra", "can_restore"), [(0, True), (1, True), (3, False)])
def test_mtp_store_requires_the_same_sliding_pages(
    runtime_engine, monkeypatch, version, extra, can_restore
):
    monkeypatch.setattr(sys.modules["vllm"], "__version__", version, raising=False)
    engine = runtime_engine
    scheduler = engine.scheduler
    scheduler.connector = type("MooncakeStoreConnector", (), {})()
    scheduler.connector.connector_scheduler = SimpleNamespace(enable_lookup=True)
    scheduler.num_spec_tokens = 4
    engine.vllm_config.num_scheduled_spec_tokens = 4
    scheduler.num_hash_lookahead_tokens = 4
    engine.vllm_config.num_hash_lookahead_tokens = 4
    scheduler.kv_cache_manager.coordinator = SimpleNamespace(
        block_pool=SimpleNamespace(num_hash_lookahead_tokens=4)
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.core.single_type_kv_cache_manager",
        SimpleNamespace(
            CircularBufferManager=type("Ring", (), {}),
            MambaManager=type("State", (), {}),
        ),
    )
    scheduler.kv_cache_config.kv_cache_groups[2] = SimpleNamespace(
        manager_cls=type("SlidingWindowManager", (), {}),
        sliding_window_reach=127 + extra,
        distinct_specs=(SimpleNamespace(),),
        prefix_cacheable=True,
    )
    metadata = engine.get_kv_cache_group_metadata()
    metadata[2].update(kind="sliding_window", sliding_window=128)
    store = (
        ("store:50051", "tenant"),
        [(128, ["fa@"], True), (128, ["sw@"], True)],
        False,
        True,
    )
    engine.collective_rpc = Mock(return_value=[store])

    report = engine_layout._engine_routing_report(engine)["layout"]
    assert report["groups"][2]["sliding_window"] == 128
    assert ("mooncake_store" in report) is can_restore
    assert "mooncake_store_probe_pending" not in report
    assert engine.collective_rpc.call_count == int(can_restore)


@pytest.mark.parametrize("public_policy", [False, True])
@pytest.mark.parametrize("extra", [0, 1, 3])
def test_local_mtp_requires_representable_window(
    runtime_engine, monkeypatch, public_policy, extra
):
    engine = runtime_engine
    # Cover both an accessor backport and a newer build without the accessor.
    version = "0.36.0" if public_policy else "0.37.0.dev0"
    monkeypatch.setattr(sys.modules["vllm"], "__version__", version, raising=False)
    scheduler = engine.scheduler
    scheduler.connector = None
    spec = scheduler.kv_cache_config.kv_cache_groups[2].kv_cache_spec
    spec.prefix_cacheable = True
    spec.num_retained_tokens = 127 + extra
    engine.vllm_config.num_scheduled_spec_tokens = 3
    if public_policy:
        scheduler.get_prefix_cache_policy = lambda: SimpleNamespace(
            hash_block_size=32,
            enable_partial_hash_hits=False,
            num_scheduled_spec_tokens=3,
            num_hash_lookahead_tokens=0,
        )
    layout = engine_layout._engine_routing_report(engine)["layout"]
    if extra > 1:
        assert layout is None
    else:
        assert layout["groups"][2]["sliding_window"] == 128


@pytest.mark.asyncio
async def test_capabilities_retries_a_failed_store_probe(runtime_engine):
    engine = runtime_engine
    publisher = engine.scheduler.get_kv_event_publisher_config()
    engine.scheduler.connector = type("MooncakeStoreConnector", (), {})()
    engine.scheduler.connector.connector_scheduler = SimpleNamespace(
        enable_lookup=True, _store_group_ids=[0]
    )
    store = (("store:50051", "tenant"), [(32, ["model@"], True)], True, True)
    engine.collective_rpc = Mock(side_effect=[RuntimeError("probe failed"), [store]])
    core = SimpleNamespace(
        call_utility_all_async=AsyncMock(
            side_effect=lambda _: [engine_layout._engine_routing_report(engine)]
        )
    )
    client = SimpleNamespace(
        get_kv_event_sources=lambda: {engine.engine_index: publisher}, engine_core=core
    )
    async with _capabilities_client(client) as http:
        first = await http.get("/kv_routing_capabilities")
        second = await http.get("/kv_routing_capabilities")
        third = await http.get("/kv_routing_capabilities")
    assert first.status_code == second.status_code == third.status_code == 200
    layout = first.json()["ranks"][0]
    assert "mooncake_store" not in layout
    assert "mooncake_store_probe_pending" not in layout
    assert second.json()["ranks"][0]["mooncake_store"]["tenant_id"] == "tenant"
    assert second.json() == third.json()
    assert engine.collective_rpc.call_count == 2


async def fetch_capabilities(monkeypatch, source_ranks, reports, *, per_rank=False):
    monkeypatch.delenv("VLLM_ALLOW_INSECURE_SERIALIZATION", raising=False)
    reports = [worker_report(layout) for layout in reports]
    sources = {
        rank: SimpleNamespace(topic=f"boot-a-rank-{rank}") for rank in source_ranks
    }
    if per_rank:
        identities = [rank.to_bytes(2, "little") for rank in source_ranks]
        reports_by_identity = {r["rank"].to_bytes(2, "little"): r for r in reports}

        async def call_utility(method, *, engine):
            assert method == engine_layout.UTILITY_METHOD
            return reports_by_identity[engine]

        core = SimpleNamespace(
            core_engines=identities, _call_utility_async=call_utility
        )
    else:
        call_utility = AsyncMock(return_value=reports)
        core = SimpleNamespace(call_utility_all_async=call_utility)
    engine_client = SimpleNamespace(
        get_kv_event_sources=lambda: sources, engine_core=core
    )
    async with _capabilities_client(engine_client) as client:
        result = await client.get("/kv_routing_capabilities")
    if not per_rank:
        call_utility.assert_awaited_once_with(engine_layout.UTILITY_METHOD)
    return result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("per_rank", "ranks"), [(True, (2, 3)), (False, (2, 3)), (False, (2,))]
)
async def test_named_utility_preserves_each_publishers_layout(
    monkeypatch, per_rank, ranks
):
    reports = {rank: rank_report(rank, size) for rank, size in zip(ranks, (64, 32))}
    reports[2]["prefill_truncates_prompt"] = True
    response = await fetch_capabilities(
        monkeypatch, ranks, list(reversed(reports.values())), per_rank=per_rank
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["schema_version"] == 1
    assert {rank["rank"]: rank for rank in payload["ranks"]} == reports


@pytest.mark.asyncio
async def test_layout_is_checked_against_live_publishers():
    report = worker_report(rank_report(2, 64))
    source = SimpleNamespace(topic=report["source"]["topic"])
    call_utility = AsyncMock(return_value=[report])
    engine_client = SimpleNamespace(
        get_kv_event_sources=lambda: {2: source},
        engine_core=SimpleNamespace(call_utility_all_async=call_utility),
    )
    async with _capabilities_client(engine_client, builtin_sources=True) as client:
        assert (await client.get("/kv_event_sources")).json() == {"builtin": True}
        initial = await client.get("/kv_routing_capabilities")
        assert initial.status_code == 200

        call_utility.side_effect = TimeoutError("EngineCore is busy")
        cached = await client.get("/kv_routing_capabilities")
        assert cached.status_code == 200
        assert cached.json() == initial.json()
        call_utility.assert_awaited_once_with(engine_layout.UTILITY_METHOD)
        call_utility.side_effect = None

        source.topic = "boot-b-rank-2"
        assert (await client.get("/kv_routing_capabilities")).status_code == 422

        new_layout = {**report["layout"], "publisher_topic": source.topic}
        call_utility.return_value = [
            {**report, "layout": new_layout, "source": {"topic": source.topic}}
        ]
        response = await client.get("/kv_routing_capabilities")
        assert response.status_code == 200
        assert response.json()["ranks"] == [new_layout]


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [False, True])
async def test_unavailable_event_sources_return_404_and_recover(cached):
    report = worker_report(rank_report(2, 64))
    get_sources = Mock(return_value={2: report["source"]})
    call_utility = AsyncMock(return_value=[report])
    engine_client = SimpleNamespace(
        get_kv_event_sources=get_sources,
        engine_core=SimpleNamespace(call_utility_all_async=call_utility),
    )
    async with _capabilities_client(engine_client) as client:
        if cached:
            assert (await client.get("/kv_routing_capabilities")).status_code == 200
        call_utility.reset_mock()
        get_sources.side_effect = RuntimeError("event publishers are not ready")
        response = await client.get("/kv_routing_capabilities")
        assert response.status_code == 404
        assert response.json() == {}
        if cached:
            call_utility.assert_not_awaited()

        call_utility.reset_mock()
        get_sources.side_effect = None
        assert (await client.get("/kv_routing_capabilities")).status_code == 200
        call_utility.assert_awaited_once_with(engine_layout.UTILITY_METHOD)


@pytest.mark.asyncio
async def test_legacy_engine_still_exports_events_without_a_verifiable_layout():
    reports = {
        1: worker_report(rank_report(1, 64)),
        2: worker_report(rank_report(2, 32)),
    }

    async def call_utility(method, *, engine):
        assert method == engine_layout.UTILITY_METHOD
        return reports[int.from_bytes(engine, "little")]

    engine_client = SimpleNamespace(
        engine_core=SimpleNamespace(
            core_engines=[b"\x01\x00", b"\x02\x00"], _call_utility_async=call_utility
        )
    )
    async with _capabilities_client(engine_client) as client:
        capabilities = await client.get("/kv_routing_capabilities")
        assert capabilities.status_code == 200
        assert capabilities.json()["ranks"] == [
            report["layout"] for report in reports.values()
        ]

        reports[2]["layout"] = None
        event_sources = await client.get("/kv_event_sources")
        assert event_sources.status_code == 200
        assert event_sources.json() == {
            str(rank): report["source"] for rank, report in reports.items()
        }
        invalid_layout = await client.get("/kv_routing_capabilities")
        assert invalid_layout.status_code == 422
        assert "ranks" not in invalid_layout.json()


def test_cache_metadata_uses_the_initialized_manager_block_size(monkeypatch):
    spec = SimpleNamespace(prefix_cacheable=True, block_size=128)
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.kv_cache_interface",
        SimpleNamespace(
            get_kv_cache_spec_kind=lambda spec: SimpleNamespace(value="full_attention")
        ),
    )
    group = SimpleNamespace(kv_cache_spec=spec)
    manager = SimpleNamespace(block_size=256)
    coordinator = SimpleNamespace(single_type_managers=[manager])
    events = make_dataclass("Events", [("topic", str)])(topic="worker")
    engine = SimpleNamespace(
        engine_index=2,
        scheduler=SimpleNamespace(
            get_kv_event_publisher_config=lambda: events,
            kv_cache_config=SimpleNamespace(kv_cache_groups=[group]),
            kv_cache_manager=SimpleNamespace(coordinator=coordinator),
        ),
    )
    metadata = engine_layout._cache_group_metadata(engine)[0]
    description = engine_layout._group_capability(metadata, spec, circular_buffer=False)
    assert description["block_size"] == 256
    assert description["prefix_replay_tokens"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reports",
    [
        [rank_report(2, 16)],
        [rank_report(2, 16), rank_report(2, 16)],
        [rank_report(2, 16), {**rank_report(3, 16), "publisher_topic": "stale-boot"}],
    ],
    ids=["missing-rank", "duplicate-rank", "stale-publisher-topic"],
)
async def test_inconsistent_publishers_refused(monkeypatch, reports):
    response = await fetch_capabilities(monkeypatch, [2, 3], reports)
    assert 400 <= response.status_code < 600
    assert response.status_code not in (404, 405)  # Router treats these as absent.
    assert "ranks" not in response.json()
