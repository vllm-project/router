"""Automatic KV routing capabilities exporter for vLLM HTTP workers.

When installed as a ``vllm.endpoint_plugins`` entry point, this module
exposes ``GET /kv_routing_capabilities`` on the worker HTTP server so
that ``vllm-router`` can discover the hybrid KV layout at runtime
instead of requiring a hand-written ``layout.json``.

The router already probes this endpoint (see
``src/kv_index/source/discovery/probe.rs`` ``fetch_http_layout``). Stock
vLLM returns 404 there; with this plugin installed the endpoint returns
a ``CacheCapabilities`` JSON document built from the engine's own
runtime state:

* per-DP-rank ``publisher_topic`` from ``EngineClient.get_kv_event_sources``;
* per-group ``kind`` / ``block_size`` / ``sliding_window`` / ``prefix_cacheable``
  / ``prefix_replay_tokens`` from the scheduler ``KVCacheConfig`` (via
  ``get_global_kv_cache_groups`` on the layer configs the workers report);
* ``hash_algorithm`` / ``prefix_caching`` / ``hash_block_size`` /
  ``speculative_tokens`` / ``hash_lookahead_tokens`` from ``VllmConfig``.

Only verified runtime facts are exported. When the engine cannot describe
itself (no prefix caching, no event sources, unknown group kind) the
endpoint returns 404 so the router falls back to plain full-attention
synthesis or load-only routing instead of guessing.

The group computation runs on the workers through a custom
``collective_rpc`` callable. vLLM ships such callables via cloudpickle
only with ``VLLM_ALLOW_INSECURE_SERIALIZATION=1`` set on the worker;
without it the endpoint answers 404 (safe fallback, no crash).
"""

from __future__ import annotations

import logging
import os
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

_logger = logging.getLogger("vllm_router.kv_capabilities")

# Manager kind -> (router kind, router spec_type). Mirrors
# vllm.v1.core.single_type_kv_cache_manager.get_kv_cache_kind.
_MANAGER_KIND_MAP: dict[str, tuple[str, str]] = {
    "full_attention": ("full_attention", "FullAttentionSpec"),
    "mla_attention": ("mla_attention", "MLAAttentionSpec"),
    "sliding_window": ("sliding_window", "SlidingWindowSpec"),
    "sliding_window_mla": ("sliding_window_mla", "SlidingWindowMLASpec"),
    "mamba": ("mamba", "MambaSpec"),
    "scratch": ("scratch", "CircularBufferSpec"),
}


def _tokens_per_state(spec: Any) -> str | None:
    if spec is None:
        return None
    value = getattr(spec, "tokens_per_state", None)
    if value is None:
        return None
    return str(int(value))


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


def _mamba_cache_mode(vllm_config: Any, group: Any) -> str | None:
    try:
        mode = vllm_config.cache_config.mamba_cache_mode  # type: ignore[attr-defined]
    except AttributeError:
        return None
    if mode == "align":
        return "align"
    return None


def group_dict(
    vllm_config: Any,
    group: Any,
    group_idx: int,
) -> dict[str, Any] | None:
    """Translate one ``KVCacheGroup`` to the router ``GroupCapability`` dict."""
    try:
        from vllm.v1.core.single_type_kv_cache_manager import get_kv_cache_kind

        kind_value = get_kv_cache_kind(
            group.manager_config, group.distinct_specs
        ).value
    except Exception:  # pragma: no cover - import guard for unit tests
        kind_value = getattr(group, "kind", None)
        if kind_value is None:
            return None

    mapped = _MANAGER_KIND_MAP.get(str(kind_value))
    if mapped is None:
        return None
    kind, spec_type = mapped

    try:
        prefix_cacheable = bool(group.prefix_cacheable)
    except Exception:
        return None
    try:
        prefix_replay = int(group.prefix_replay_tokens or 0)
    except Exception:
        prefix_replay = 0

    sliding_window = None
    params = getattr(group.manager_config, "params", None)
    if params is not None:
        sliding_window = getattr(params, "sliding_window", None)
    if sliding_window is not None:
        sliding_window = int(sliding_window)

    # Per-group spec details come from the group's distinct specs.
    spec = None
    specs = getattr(group, "distinct_specs", ()) or ()
    if specs:
        spec = specs[0]

    entry: dict[str, Any] = {
        "group_idx": int(group_idx),
        "kind": kind,
        "spec_type": spec_type,
        "block_size": int(group.block_size),
        "prefix_cacheable": prefix_cacheable,
        "prefix_replay_tokens": prefix_replay,
    }
    if sliding_window is not None:
        entry["sliding_window"] = sliding_window
    if kind == "mamba":
        mode = _mamba_cache_mode(vllm_config, group)
        if mode is None:
            # Router admits MambaSpec only in align mode; refuse the
            # whole contract rather than publish a group it rejects.
            return None
        entry["mamba_cache_mode"] = mode
    if kind in ("mla_attention", "sliding_window_mla"):
        tps = _tokens_per_state(spec)
        if tps is not None:
            entry["tokens_per_state"] = tps
        role = _cache_role(spec)
        if role is not None:
            entry["cache_role"] = role
    if kind == "scratch":
        # Router only admits scratch groups shaped as a 1-token ring.
        entry["tokens_per_state"] = entry.get("tokens_per_state", "1")
    return entry


def build_capabilities(
    *,
    model: str,
    weight_version: str,
    hash_algorithm: str,
    hash_block_size: int | None,
    hash_lookahead_tokens: int,
    speculative_tokens: int,
    prefix_caching: bool,
    full_hashes: bool,
    ranks: list[dict[str, Any]],
    adapters: list[dict[str, Any]] | None = None,
    partial_hash_hits: bool = False,
) -> dict[str, Any]:
    """Assemble a ``CacheCapabilities`` document for the router.

    ``ranks`` entries must carry ``rank``, ``publisher_topic`` and the
    full ``groups`` list (see :func:`group_dict`).
    """
    out_ranks: list[dict[str, Any]] = []
    for rank in ranks:
        groups = list(rank["groups"])
        entry: dict[str, Any] = {
            "rank": int(rank["rank"]),
            "declared_groups": len(groups),
            "model": model,
            "weight_version": weight_version,
            "publisher_topic": rank["publisher_topic"],
            "instance_topic": True,
            "hash_algorithm": hash_algorithm,
            "full_hashes": full_hashes,
            "hash_lookahead_tokens": int(hash_lookahead_tokens),
            "speculative_tokens": int(speculative_tokens),
            "prefix_caching": bool(prefix_caching),
            "partial_hash_hits": bool(partial_hash_hits),
            "groups": groups,
        }
        if hash_block_size is not None:
            entry["hash_block_size"] = int(hash_block_size)
        # Router needs either root_hash or hash_seed to verify the hash
        # chain; default vLLM seed matches the router's plain-full default.
        entry["hash_seed"] = os.environ.get("PYTHONHASHSEED", "vllm-none-hash")
        if entry["hash_seed"] == "":
            entry["hash_seed"] = "vllm-none-hash"
        if speculative_tokens != 0 and int(hash_lookahead_tokens) == 0:
            # Router requires an explicit tail-drop declaration when
            # speculation runs with zero hash lookahead. The engine
            # group that drops the tail is not derivable from the
            # frontend alone, so declare the empty list (skip the drop)
            # only when the lookup rule in verify_layout accepts it;
            # otherwise the layout is rejected and the router stays
            # load-only instead of over-crediting. See
            # verify_layout's speculative contract check.
            entry["tail_drop_groups"] = []
        out_ranks.append(entry)
    return {
        "schema_version": 1,
        "adapters": list(adapters or []),
        "ranks": out_ranks,
    }


def _hash_block_size(cache_config: Any, groups: list[dict[str, Any]]) -> int | None:
    """Mirror ``resolve_kv_cache_block_sizes`` in vLLM.

    An explicit ``hash_block_size`` wins, then ``prefix_match_unit``,
    then the GCD of the prefix-cacheable group block sizes (or all group
    sizes when none is cacheable). Returning ``None`` is safer than
    guessing a granularity.
    """
    from math import gcd

    def _positive(value: Any) -> int | None:
        try:
            number = int(value)
        except (TypeError, ValueError):
            return None
        return number if number > 0 else None

    for value in (
        getattr(cache_config, "hash_block_size", None),
        getattr(cache_config, "prefix_match_unit", None),
    ):
        resolved = _positive(value)
        if resolved is not None:
            return resolved
    sizes = [
        int(group["block_size"])
        for group in groups
        if group.get("prefix_cacheable") and int(group.get("block_size") or 0) > 0
    ]
    if not sizes:
        sizes = [
            int(group["block_size"])
            for group in groups
            if int(group.get("block_size") or 0) > 0
        ]
    result = 0
    for size in sizes:
        result = gcd(result, size)
    return result or None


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


def _speculative_tokens(vllm_config: Any) -> int:
    speculative = getattr(vllm_config, "speculative_config", None)
    if speculative is None:
        return 0
    value = getattr(speculative, "num_speculative_tokens", None)
    if value is None:
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _hash_lookahead(vllm_config: Any) -> int:
    value = getattr(vllm_config, "num_hash_lookahead_tokens", 0) or 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _worker_kv_groups_summary(worker: Any) -> list[dict[str, Any]] | None:
    """Worker-side summary, invoked inside each worker via ``collective_rpc``.

    ``EngineClient.collective_rpc`` accepts a callable and runs it as
    ``func(worker)`` on every worker, so the grouping happens here and
    only plain dicts cross the wire. The alternative -- shipping
    ``KVCacheLayerConfig``/``KVCacheSpec`` objects through the msgpack
    output channel -- crashes the EngineCore output thread with
    ``TypeError: Object of type <class 'abc.ABCMeta'> is not
    serializable``; the endpoint would hang and every later request
    would fail to encode its outputs.
    """
    from vllm.v1.core.kv_cache_planning import get_global_kv_cache_groups

    vllm_config = worker.vllm_config
    layer_configs = worker.get_kv_cache_layer_configs()
    groups = get_global_kv_cache_groups(vllm_config, [dict(layer_configs)])
    out: list[dict[str, Any]] = []
    for idx, group in enumerate(groups):
        entry = group_dict(vllm_config, group, idx)
        if entry is None:
            # Unknown group kind: refuse to publish a partial contract.
            return None
        out.append(entry)
    return out or None


async def _collect_groups(
    vllm_config: Any, engine_client: Any
) -> list[dict[str, Any]] | None:
    try:
        # EngineClient.collective_rpc is async on AsyncLLM and sync on
        # other clients; await both shapes. The callable is executed on
        # each worker (``func(worker)``). Every worker must report the
        # same groups: publishing a first-wins subset of a heterogeneous
        # pool would silently mis-describe the other workers, so a
        # mismatch refuses the whole contract (safe 404 fallback).
        import inspect

        maybe = engine_client.collective_rpc(_worker_kv_groups_summary)
        results = await maybe if inspect.isawaitable(maybe) else maybe
        if not results:
            return None
        per_worker = list(results) if isinstance(results, (list, tuple)) else [results]
        if not per_worker or any(not w for w in per_worker):
            return None
        groups = [dict(g) for g in per_worker[0]]
        if not groups:
            return None
        if any([dict(g) for g in w] != groups for w in per_worker[1:]):
            _logger.warning(
                "workers report divergent kv groups; refusing capabilities"
            )
            return None
        return groups
    except Exception:
        _logger.warning("kv groups collection failed", exc_info=True)
        return None


class KvCapabilitiesPlugin:
    """Endpoint plugin exposing ``GET /kv_routing_capabilities``."""

    name = "vllm-router-kv-capabilities"
    required_tasks = None

    def attach_router(self, app: FastAPI) -> None:  # noqa: N802 - protocol name
        @app.get("/kv_routing_capabilities")
        async def kv_routing_capabilities(request: Request) -> JSONResponse:
            app_state = request.app.state
            engine_client = getattr(app_state, "engine_client", None)
            vllm_config = getattr(app_state, "vllm_config", None)
            if engine_client is None or vllm_config is None:
                return JSONResponse({}, status_code=404)

            try:
                sources = engine_client.get_kv_event_sources()
            except Exception:
                sources = {}
            if not sources:
                return JSONResponse({}, status_code=404)

            cache_config = getattr(vllm_config, "cache_config", None)
            if cache_config is None or not getattr(
                cache_config, "enable_prefix_caching", False
            ):
                return JSONResponse({}, status_code=404)

            model = _model_id(vllm_config)
            if not model:
                return JSONResponse({}, status_code=404)

            hash_algorithm = str(
                getattr(cache_config, "prefix_caching_hash_algo", "") or ""
            )
            if hash_algorithm != "sha256_cbor":
                return JSONResponse({}, status_code=404)

            groups = await _collect_groups(vllm_config, engine_client)
            if groups is None:
                return JSONResponse({}, status_code=404)

            hash_block_size = _hash_block_size(cache_config, groups)

            ranks: list[dict[str, Any]] = []
            # Deterministic DP-rank order regardless of dict ordering.
            for rank in sorted(sources):
                topic = getattr(sources[rank], "topic", "") or ""
                if not topic:
                    # A rank without a topic cannot be verified; refuse
                    # the whole contract rather than half-publish it.
                    return JSONResponse({}, status_code=404)
                ranks.append({"rank": int(rank), "publisher_topic": topic})

            speculative = _speculative_tokens(vllm_config)
            lookahead = _hash_lookahead(vllm_config)
            full_hashes = (
                os.environ.get("VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES", "0") != "1"
            )

            payload = build_capabilities(
                model=model,
                weight_version="default",
                hash_algorithm=hash_algorithm,
                hash_block_size=hash_block_size,
                hash_lookahead_tokens=lookahead,
                speculative_tokens=speculative,
                prefix_caching=True,
                full_hashes=full_hashes,
                ranks=[
                    {**rank, "groups": [dict(g) for g in groups]} for rank in ranks
                ],
            )
            return JSONResponse(payload)

    async def init_state(
        self, engine_client: Any, state: Any, args: Any
    ) -> None:  # noqa: N802 - protocol name
        return None


def make_kv_capabilities_plugin() -> KvCapabilitiesPlugin:
    return KvCapabilitiesPlugin()


def init_kv_general_plugin() -> None:
    """Entry point for ``vllm.general_plugins``.

    The endpoint plugin alone is sufficient for HTTP workers: it reads
    the frontend ``VllmConfig`` plus the layer configs the workers
    report through ``collective_rpc``. This hook exists so the same
    package can be allowlisted as a general plugin without side
    effects; EngineCore patching is intentionally avoided to keep the
    exporter purely additive.
    """
    return None


__all__ = [
    "KvCapabilitiesPlugin",
    "build_capabilities",
    "group_dict",
    "init_kv_general_plugin",
    "make_kv_capabilities_plugin",
]
