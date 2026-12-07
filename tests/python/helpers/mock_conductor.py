"""Minimal in-process Mooncake Conductor stand-in for router integration tests.

It implements the four endpoints the router uses, with the wire formats taken
from Conductor's own parser (`mooncake-conductor/src/kvevent/event_manager.cpp`):

* ``POST /query``      msgpack in/out, flat snake_case keys, ``token_ids`` as a
                       binary blob of little-endian int32 (an int array is also
                       accepted).
* ``POST /register``   msgpack, eight whitelisted keys plus a four-key
                       ``hash_profile``; ``root_digest`` is *not* accepted as
                       input.
* ``POST /unregister`` msgpack, ``instance_id`` + ``tenant_id`` + ``dp_rank``.
* ``GET  /services``   msgpack, PascalCase fields (``InstanceID``, ``DPRank``).

Residency is scripted rather than derived from events: a test assigns tier
ceilings per ``(instance_id, dp_rank)`` and the stand-in answers with the
conductor-shaped cumulative ceilings. That keeps the router side honest about
its own job (translate, credit, degrade) without re-implementing Conductor's
event ingestion.

The stand-in also records every request so a test can assert call counts
(one dense query per request, exact unregister coverage) and can be told to
fail or to answer with a deliberately broken body.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

import msgpack


class Residency:
    """Tier ceilings, in tokens, for one (instance, rank)."""

    def __init__(self, device=0, cpu_local=0, cpu_share=0, disk=0):
        self.device = device
        self.cpu_local = cpu_local
        self.cpu_share = cpu_share
        self.disk = disk

    def as_msgpack(self):
        return {
            "device": self.device,
            "cpu_local": self.cpu_local,
            "cpu_share": self.cpu_share,
            "disk": self.disk,
        }


class MockConductor:
    def __init__(self, host="127.0.0.1", port=0):
        self._lock = threading.Lock()
        self._services: dict[tuple[str, int], dict] = {}
        # (instance_id, rank) -> Residency
        self._residency: dict[tuple[str, int], Residency] = {}
        self.requests: list[tuple[str, bytes]] = []
        # Scripted failures: "unavailable" answers 503, "rejected" 400.
        self.mode: str | None = None
        # When set, /query answers with this raw body instead of the script.
        self.query_body_override: bytes | None = None
        # When set, called as f(instance_id, rank) -> Residency | None.
        self.residency_hook: Callable[[str, int], Residency | None] | None = None

        self._server = ThreadingHTTPServer((host, port), self._handler())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self.url = f"http://{host}:{self._server.server_address[1]}"

    # -- test control -----------------------------------------------------
    def set_residency(self, instance_id, rank, residency: Residency):
        with self._lock:
            self._residency[(instance_id, rank)] = residency

    def clear(self):
        with self._lock:
            self._residency.clear()

    def drop_registrations(self):
        """Simulate a Conductor restart: registrations vanish, index stays."""
        with self._lock:
            self._services.clear()

    def registered(self):
        with self._lock:
            return sorted(self._services)

    def request_paths(self):
        with self._lock:
            return [path for path, _ in self.requests]

    def close(self):
        self._server.shutdown()
        self._server.server_close()

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def _pack(value) -> bytes:
        return msgpack.packb(value, use_bin_type=True)

    @staticmethod
    def _unpack(body: bytes):
        return msgpack.unpackb(body, raw=False, strict_map_key=False)

    def _query_answer(self, body) -> bytes:
        request = self._unpack(body)
        model = request["model"]
        block_size = int(request["block_size"])
        tokens = request["token_ids"]
        if isinstance(tokens, bytes):
            count = len(tokens) // 4
            token_ids = [
                int.from_bytes(tokens[i * 4 : i * 4 + 4], "little", signed=True)
                for i in range(count)
            ]
        else:
            token_ids = [int(t) for t in tokens]

        instances = {}
        with self._lock:
            services = dict(self._services)
            residency = dict(self._residency)
        hook = self.residency_hook
        by_instance: dict[str, list[int]] = {}
        for (instance_id, rank), service in services.items():
            if service["modelname"] != model or service["block_size"] != block_size:
                continue
            by_instance.setdefault(instance_id, []).append(rank)

        for instance_id, ranks in by_instance.items():
            rank_matches = {}
            dp = {}
            aggregate = {"device": 0, "cpu_local": 0, "cpu_share": 0, "disk": 0}
            for rank in sorted(ranks):
                hit = None
                if hook is not None:
                    hit = hook(instance_id, rank)
                if hit is None:
                    hit = residency.get((instance_id, rank))
                if hit is None:
                    hit = Residency()
                # Conductor clamps every ceiling to the queried length.
                disk = min(hit.disk, len(token_ids))
                cpu_share = min(hit.cpu_share, disk)
                cpu_local = min(hit.cpu_local, cpu_share)
                device = min(hit.device, cpu_local)
                rank_matches[str(rank)] = {
                    "device": device,
                    "cpu_local": cpu_local,
                    "cpu_share": cpu_share,
                    "disk": disk,
                }
                dp[str(rank)] = device
                aggregate["device"] = max(aggregate["device"], device)
                aggregate["cpu_local"] = max(aggregate["cpu_local"], cpu_local)
                aggregate["cpu_share"] = max(aggregate["cpu_share"], cpu_share)
                aggregate["disk"] = max(aggregate["disk"], disk)
            instances[instance_id] = {
                "longest_matched": aggregate["disk"],
                "dp": dp,
                "rank_matches": rank_matches,
                **aggregate,
            }
        return self._pack({"instances": instances})

    def _services_answer(self) -> bytes:
        with self._lock:
            services = list(self._services.values())
        # PascalCase: Conductor serializes ServiceConfig field names verbatim.
        return self._pack(
            {
                "count": len(services),
                "services": [
                    {
                        "Endpoint": service["endpoint"],
                        "ReplayEndpoint": service.get("replay_endpoint") or "",
                        "Type": service["type"],
                        "ModelName": service["modelname"],
                        "LoraName": service.get("lora_name") or "",
                        "TenantID": service["tenant_id"],
                        "InstanceID": service["instance_id"],
                        "BlockSize": service["block_size"],
                        "DPRank": service["dp_rank"],
                        "CacheGroup": 0,
                        "HashProfile": service["hash_profile"],
                    }
                    for service in services
                ],
            }
        )

    def _handler(conductor_self):
        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):
                pass

            def _reply(self, status, body: bytes, content_type="application/msgpack"):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _error(self, status, message):
                self._reply(status, conductor_self._pack({"error": message}))

            def do_GET(self):
                with conductor_self._lock:
                    conductor_self.requests.append((self.path, b""))
                if conductor_self.mode == "unavailable":
                    self._error(503, "scripted outage")
                    return
                if self.path == "/services":
                    self._reply(200, conductor_self._services_answer())
                else:
                    self._error(405, "method not allowed")

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length)
                with conductor_self._lock:
                    conductor_self.requests.append((self.path, body))
                if conductor_self.mode == "unavailable":
                    self._error(503, "scripted outage")
                    return
                if conductor_self.mode == "rejected":
                    self._error(400, "scripted rejection")
                    return
                try:
                    if self.path == "/query":
                        if conductor_self.query_body_override is not None:
                            self._reply(200, conductor_self.query_body_override)
                            return
                        self._reply(200, conductor_self._query_answer(body))
                    elif self.path == "/register":
                        service = conductor_self._unpack(body)
                        allowed = {
                            "endpoint",
                            "replay_endpoint",
                            "type",
                            "modelname",
                            "lora_name",
                            "tenant_id",
                            "instance_id",
                            "block_size",
                            "dp_rank",
                            "cache_group",
                            "hash_profile",
                        }
                        unknown = set(service) - allowed
                        if unknown:
                            self._error(400, f"unknown_field {sorted(unknown)}")
                            return
                        profile = service["hash_profile"]
                        if set(profile) - {
                            "strategy",
                            "algorithm",
                            "index_projection",
                            "python_hash_seed",
                        }:
                            self._error(400, "unknown hash_profile field")
                            return
                        seed = profile["python_hash_seed"]
                        if seed != "random" and not (
                            seed.isdigit() and 0 <= int(seed) <= 4294967295
                        ):
                            # Mirror Conductor's ValidatePythonHashSeed.
                            self._error(400, "invalid python_hash_seed")
                            return
                        key = (service["instance_id"], int(service["dp_rank"]))
                        with conductor_self._lock:
                            conductor_self._services[key] = service
                        self._reply(
                            200,
                            conductor_self._pack(
                                {
                                    "status": "registered successfully",
                                    "instance_id": service["instance_id"],
                                }
                            ),
                        )
                    elif self.path == "/unregister":
                        request = conductor_self._unpack(body)
                        key = (request["instance_id"], int(request["dp_rank"]))
                        with conductor_self._lock:
                            conductor_self._services.pop(key, None)
                        self._reply(
                            200,
                            conductor_self._pack(
                                {
                                    "status": "unregistered successfully",
                                    "removed_instances": [
                                        f"{key[0]}|{request['tenant_id']}|{key[1]}"
                                    ],
                                }
                            ),
                        )
                    else:
                        self._error(404, "no such endpoint")
                except Exception as error:  # noqa: BLE001 - test double
                    self._error(400, f"bad request: {error}")

        return Handler


def load_config(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
