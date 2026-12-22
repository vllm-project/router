"""Expose the worker KV layout through the vLLM HTTP endpoint plugin."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from . import engine_layout

_logger = logging.getLogger(__name__)


def _read_event_sources(get_sources: Callable[[], dict[int, Any]]) -> dict[int, Any]:
    try:
        return get_sources()
    except Exception:
        _logger.warning("Could not read KV event sources", exc_info=True)
        return {}


async def _rank_reports(
    request: Request,
) -> dict[int, dict[str, Any]] | None:
    engine_client = getattr(request.app.state, "engine_client", None)
    if engine_client is None:
        return {}
    try:
        return await engine_layout.collect_rank_reports(engine_client)
    except Exception:
        _logger.warning("Could not read KV layout from the engine", exc_info=True)
        return None


class KvCapabilitiesPlugin:
    """Endpoint plugin exposing ``GET /kv_routing_capabilities``."""

    name = "vllm-router-kv-aware"
    required_tasks = None

    def attach_router(self, app: FastAPI) -> None:  # noqa: N802 - protocol name
        cached_layout: tuple[Any, dict[int, str | None], dict[str, Any]] | None = None

        if not any(
            getattr(route, "path", None) == "/kv_event_sources" for route in app.routes
        ):

            @app.get("/kv_event_sources")
            async def kv_event_sources(request: Request) -> JSONResponse:
                reports = await _rank_reports(request) or {}
                return JSONResponse(
                    {rank: report["source"] for rank, report in reports.items()}
                )

        @app.get("/kv_routing_capabilities")
        async def kv_routing_capabilities(request: Request) -> JSONResponse:
            nonlocal cached_layout
            engine_client = getattr(request.app.state, "engine_client", None)
            get_sources = getattr(engine_client, "get_kv_event_sources", None)
            if cached_layout is not None:
                owner, topics, payload = cached_layout
                # The ready publisher topics identify each engine generation.
                if engine_client is owner and callable(get_sources):
                    sources = _read_event_sources(get_sources)
                    if not sources:
                        cached_layout = None
                        return JSONResponse({}, status_code=404)
                    current = {
                        rank: engine_layout.publisher_topic(source)
                        for rank, source in sources.items()
                    }
                    if current == topics:
                        return JSONResponse(payload)
                cached_layout = None

            reports = await _rank_reports(request)
            if reports is None:
                return JSONResponse(
                    {"error": "Invalid per-rank KV report"}, status_code=422
                )
            if not reports:
                return JSONResponse({}, status_code=404)

            sources = (
                _read_event_sources(get_sources)
                if callable(get_sources)
                else {rank: report["source"] for rank, report in reports.items()}
            )
            if not sources:
                return JSONResponse({}, status_code=404)

            topics = {
                rank: engine_layout.publisher_topic(source)
                for rank, source in sources.items()
            }
            if sources.keys() == reports.keys():
                layouts = []
                complete = True
                for rank, report in sorted(reports.items()):
                    layout = report.get("layout")
                    topic = topics[rank]
                    if (
                        not isinstance(layout, dict)
                        or layout.get("rank") != rank
                        or not topic
                        or layout.get("publisher_topic") != topic
                    ):
                        break
                    if layout.get("mooncake_store_probe_pending"):
                        complete = False
                        layout = dict(layout)
                        layout.pop("mooncake_store_probe_pending")
                    layouts.append(layout)
                else:
                    payload = {"schema_version": 1, "ranks": layouts}
                    if callable(get_sources) and complete:
                        cached_layout = (engine_client, topics, payload)
                    return JSONResponse(payload)
            return JSONResponse(
                {"error": "KV layouts did not match the event publishers"},
                status_code=422,
            )

    async def init_state(self, engine_client: Any, state: Any, args: Any) -> None:  # noqa: N802 - protocol name
        return None


def make_kv_capabilities_plugin() -> KvCapabilitiesPlugin:
    return KvCapabilitiesPlugin()
