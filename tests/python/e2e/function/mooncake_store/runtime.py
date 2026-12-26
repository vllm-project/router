"""Real Router + cold HTTP workers + Mooncake's live ZMQ wire protocol."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from contextlib import ExitStack
import json
import re
import time
from uuid import uuid4

import msgpack
import zmq

from tests.python.e2e.helpers.kv_events import KvEventProxy
from tests.python.e2e.helpers.kv_runtime import (
    ResponseGate,
    Scenario,
    Worker,
    WorkerGateway,
    wait_for,
)
from tests.python.helpers.mock_worker import KV_HASH_SEED, kv_store

BLOCK = 16
MASTER = "store:50051"
TENANT = "default"
_DEFAULT_ACCESS = object()

# Exact per-request credit and native event ACKs currently have no public
# observation endpoint. Keep their log parsing together and fail on missing
# observations, so a log change cannot silently turn into zero credit.
_SEQUENCE_LOG = re.compile(r"\bkv_index (?:live|replay) sequence advanced\b")
_DECISION_LOG = re.compile(r"\bKV prefix decision\b")
_LOG_FIELDS = re.compile(
    r'\b(source|rank|seq|worker|input_tokens|new_prefill_tokens)=("[^\"]*"|\S+)'
)


def _log_fields(line, marker):
    if not marker.search(line):
        return {}
    return {name: value.strip('"') for name, value in _LOG_FIELDS.findall(line)}


def pool(*, prefix="acc-model", shards=1, mixed=True, tenant=TENANT, backend=MASTER):
    return {
        "data_master": backend,
        "backend_id": backend,
        "tenant_id": tenant,
        "allow_mixed_media": mixed,
        "groups": [
            {
                "group_idx": 0,
                "chunk_tokens": BLOCK,
                "object_prefixes": [
                    f"{prefix}@tp_rank:{rank}@pcp0@dcp0@pp_rank:0@group:0@"
                    for rank in range(shards)
                ],
            }
        ],
    }


def layout(worker, access, *, groups=None, partial=False, adapters=()):
    rank = {
        "rank": worker.rank,
        "model": "acc-model",
        "weight_version": "acc-v1",
        "publisher_topic": worker.events.topic.decode(),
        "instance_topic": True,
        "hash_algorithm": "sha256_cbor",
        "hash_seed": KV_HASH_SEED,
        "full_hashes": True,
        "hash_block_size": BLOCK,
        "hash_lookahead_tokens": 0,
        "speculative_tokens": 0,
        "prefix_caching": True,
        "partial_hash_hits": partial,
        "declared_groups": len(groups) if groups else 1,
        "groups": groups
        or [
            {
                "group_idx": 0,
                "kind": "full_attention",
                "spec_type": "FullAttentionSpec",
                "block_size": BLOCK,
                "prefix_cacheable": True,
                "prefix_replay_tokens": 0,
            }
        ],
    }
    if access is not None:
        rank["mooncake_store"] = deepcopy(access)
    return {"schema_version": 1, "adapters": list(adapters), "ranks": [rank]}


class StorePublisher:
    """No replay or inventory: only events observed on the current connection."""

    def __init__(self):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.XPUB)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.XPUB_VERBOSE, 1)
        self.socket.bind_to_random_port("tcp://127.0.0.1")
        self.endpoint = self.socket.last_endpoint.decode()
        self.sequence = 0

    def wait_subscribed(self):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if self.socket.poll(50) and self.socket.recv() == b"\x01":
                return
        raise AssertionError("Router did not subscribe to the Store's empty topic")

    def assert_unsubscribed(self, timeout=1):
        """Bounded negative handshake observation on the actual XPUB socket."""
        deadline = time.monotonic() + timeout
        while (remaining := deadline - time.monotonic()) > 0:
            if self.socket.poll(max(1, int(min(remaining, 0.05) * 1000))):
                assert self.socket.recv() != b"\x01", "Unexpected Store subscription"

    def publish(
        self, events=(), *, sequence=None, payload=None, topic=b"", frames=None
    ):
        if sequence is not None:
            self.sequence = sequence
        if payload is None:
            payload = msgpack.packb([time.time(), list(events), 0], use_bin_type=True)
        self.socket.send_multipart(
            frames
            if frames is not None
            else [topic, self.sequence.to_bytes(8, "big"), payload]
        )
        self.sequence += 1

    def disconnect(self):
        self.socket.close()

    def reconnect(self):
        self.socket = self.context.socket(zmq.XPUB)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.XPUB_VERBOSE, 1)
        self.socket.bind(self.endpoint)
        self.sequence = 0
        self.wait_subscribed()

    def close(self):
        self.socket.close()
        self.context.term()


class ColdWorker(Worker):
    """Never warm local KV as a side effect of an assertion or a barrier probe."""

    def prime(self, _tokens):
        return 0


class StoreCase(Scenario):
    def __init__(
        self,
        directory,
        *,
        access=_DEFAULT_ACCESS,
        groups=None,
        partial=False,
        operator=None,
        enabled=True,
        pd=False,
        dp=False,
        adapters=(),
        decode_access=None,
        pd_connector="nixl",
        shared_pool=False,
        master_late=False,
        test_idle_ttl=None,
    ):
        super().__init__(directory)
        directory.mkdir(parents=True)
        assert not (shared_pool and (pd or dp))
        self.master = StorePublisher()
        self.master_late = master_late
        self.test_idle_ttl = test_idle_ttl
        if master_late:
            self.master.disconnect()
        self.retired = []
        self.shared_pool = shared_pool
        self.control_worker = 2 if shared_pool else 1
        self.access = deepcopy(pool() if access is _DEFAULT_ACCESS else access)
        self.control = pool(prefix="control")
        self.groups = groups
        self.partial = partial
        self.operator = operator
        self.enabled = enabled
        self.pd_mode = pd
        self.dp = dp
        self.adapters = adapters
        self.decode_access = decode_access
        self.pd_connector = pd_connector
        self.marker = 1_000_000
        self.router_options = None

    def start(self):
        count = 4 if self.pd_mode else (3 if self.shared_pool else 2)
        for index in range(count):
            proxy = KvEventProxy()
            self.proxies.append(proxy)
            worker = ColdWorker(proxy)
            self.workers.append(worker)
            self.gateways.append(WorkerGateway(worker))
        self.workers[0].capabilities = layout(
            self.workers[0],
            self.access,
            groups=self.groups,
            partial=self.partial,
            adapters=self.adapters,
        )
        self.workers[1].capabilities = layout(
            self.workers[1], self.access if self.shared_pool else self.control
        )
        if self.shared_pool:
            self.workers[2].capabilities = layout(self.workers[2], self.control)
        if self.pd_mode:
            self.workers[2].capabilities = layout(self.workers[2], self.decode_access)
            self.workers[3].capabilities = layout(self.workers[3], None)
        if self.dp:
            self.workers[1].rank = 1
            self.workers[1].capabilities = layout(self.workers[1], self.control)
            self.gateways[0].rank_workers = dict(enumerate(self.workers))
            self.workers[0].capabilities["ranks"].extend(
                self.workers[1].capabilities["ranks"]
            )
        for worker in self.workers:
            worker.clear()
        if self.adapters:
            handler = self.gateways[0].server.RequestHandlerClass
            original_get = handler.do_GET
            entries = [
                {"id": "acc-model", "object": "model"},
                *[
                    {
                        "id": adapter["name"],
                        "root": adapter["path"],
                        "parent": "acc-model",
                        "object": "model",
                    }
                    for adapter in self.adapters
                ],
            ]

            def get_with_adapters(request):
                if request.path == "/v1/models":
                    request.send_json({"data": entries})
                else:
                    original_get(request)

            handler.do_GET = get_with_adapters
        extra = (
            ["--mooncake-store-events", self.master.endpoint] if self.enabled else []
        )
        if self.pd_mode:
            extra += ["--kv-connector", self.pd_connector]
        if self.dp:
            extra += ["--intra-node-data-parallel-size", "2"]
        if self.operator is not None:
            configured = deepcopy(self.workers[0].capabilities)
            for rank in configured["ranks"]:
                rank.pop("publisher_topic", None)
                rank.pop("instance_topic", None)
            configured["mooncake_pools"] = deepcopy(self.operator)
            path = self.directory / "layout.json"
            path.write_text(json.dumps({self.gateways[0].url: configured}))
            extra += ["--kv-hybrid-layout", str(path)]
        indices = tuple(range(count)) if not self.dp else (0,)
        if self.pd_mode and self.pd_connector == "mooncake":
            # Serve the minimal startup bootstrap on each Prefill mock's own
            # ephemeral port; no fixed port or real Mooncake service is needed.
            for gateway in self.gateways[:2]:
                handler = gateway.server.RequestHandlerClass
                original_get = handler.do_GET
                engine_id = gateway.worker.instance_id

                def get_with_bootstrap(
                    request, original=original_get, engine=engine_id
                ):
                    if request.path == "/query":
                        request.send_json({"0": {"engine_id": engine}})
                    else:
                        original(request)

                handler.do_GET = get_with_bootstrap
                extra += ["--prefill", gateway.url, str(gateway.server.server_port)]
            # Scenario adds the Decode URLs; Prefill URLs above carry the
            # explicit bootstrap ports required by Mooncake's startup query.
            indices = (2, 3)
        self.router_options = dict(
            worker_indices=indices,
            cache_workers=tuple(range(count)),
            pd=self.pd_mode,
            static_events=False,
            extra_args=extra,
            extra_env=(
                {"VLLM_ROUTER_TEST_MOONCAKE_IDLE_TTL_SECS": str(self.test_idle_ttl)}
                if self.test_idle_ttl is not None
                else {}
            ),
        )
        self.start_router(**self.router_options)
        if self.enabled and not self.master_late:
            self.master.wait_subscribed()
            self.barrier()
        return self

    def objects(
        self,
        tokens,
        *,
        access=None,
        count=None,
        medium="cpu",
        operation="stored",
        group=0,
        shards=None,
        adapter=None,
    ):
        access = self.access if access is None else access
        declaration = next(g for g in access["groups"] if g["group_idx"] == group)
        chunk = declaration["chunk_tokens"]
        size = (len(tokens) - 1) // chunk * chunk if count is None else count
        hashes = kv_store(tokens[:size], BLOCK, adapter=adapter)["block_hashes"]
        prefixes = declaration["object_prefixes"]
        return [
            {
                "event_type": operation,
                "backend_id": access["backend_id"],
                "tenant_id": access["tenant_id"],
                "object_key": prefix + hashes[end // BLOCK - 1].hex(),
                "medium": medium,
            }
            for end in range(chunk, size + 1, chunk)
            for slot, prefix in enumerate(prefixes)
            if shards is None or slot in shards
        ]

    @staticmethod
    def clear(access):
        return dict(
            event_type="cleared",
            backend_id=access["backend_id"],
            tenant_id=access["tenant_id"],
        )

    def barrier(self, events=(), **wire):
        """A control prefix in the NEXT batch proves all prior projections applied."""
        self.marker += 1
        prompt = [self.marker] * (BLOCK + 1)
        self.master.publish(events, **wire)
        # The adapter visits pools separately. A following batch fences the
        # whole preceding batch even if the control pool is visited first.
        self.master.publish(self.objects(prompt, access=self.control))

        def applied():
            result, credit = self.observe(prompt)
            return credit == 9 and result["worker"] == (
                0 if self.dp else self.control_worker
            )

        wait_for(applied, "Store control prefix applied")
        return prompt

    def local(self, index, tokens, count):
        source = self.workers[index]
        event = kv_store(tokens[:count], BLOCK)
        before = len(self.lines())
        seq = self.proxies[index].publish_worker_events([event], rank=source.rank)
        # Native HTTP discovery uses instance IDs for both regular and P/D
        # sources; static P/D sources use URLs, which this suite does not use.
        owner = self.workers[0].instance_id if self.dp else source.instance_id

        def applied():
            for line in self.lines()[before:]:
                fields = _log_fields(line, _SEQUENCE_LOG)
                if (
                    fields.get("source") == owner
                    and fields.get("rank") == str(source.rank)
                    and fields.get("seq") == str(seq)
                ):
                    return True
            return False

        wait_for(applied, f"worker {index} rank {source.rank} local event")

    def decision(self, worker_index, *, after, input_tokens=None, rank=None):
        target = self.gateways[worker_index].url
        if rank is not None:
            target += f"@{rank}"

        def observed():
            for line in reversed(self.lines()[after:]):
                fields = _log_fields(line, _DECISION_LOG)
                if fields.get("worker") != target:
                    continue
                if input_tokens is not None and fields.get("input_tokens") != str(
                    input_tokens
                ):
                    continue
                if "new_prefill_tokens" in fields:
                    return int(fields["new_prefill_tokens"]) + 1
            return None

        return wait_for(observed, f"KV decision for worker {worker_index}") - 1

    def wait_credit(self, tokens, credit, *, worker=None):
        def observed():
            result, actual = self.observe(tokens)
            return (
                result
                if actual == credit and (worker is None or result["worker"] == worker)
                else None
            )

        return wait_for(observed, f"Router credit {credit} for worker {worker}")

    def wait_pd_idle(self):
        wait_for(
            lambda: all(
                self.metric(metric) == 0
                for metric in (
                    "vllm_router_pd_active_prefill_tokens",
                    "vllm_router_pd_active_decode_tokens",
                    "vllm_router_pd_pending_decode_tokens",
                )
            ),
            "all P/D token reservations released",
        )

    def replace_worker(self, index):
        """Replace a detached worker with a new identity, topic and HTTP URL."""
        previous = self.workers[index]
        proxy = KvEventProxy()
        worker = ColdWorker(proxy)
        worker.rank = previous.rank
        worker.capabilities = deepcopy(previous.capabilities)
        for rank in worker.capabilities["ranks"]:
            rank["publisher_topic"] = proxy.topic.decode()
        gateway = WorkerGateway(worker)
        self.retired.append((self.gateways[index], self.proxies[index]))
        self.workers[index] = worker
        self.proxies[index] = proxy
        self.gateways[index] = gateway
        worker.clear()
        assert worker.instance_id != previous.instance_id

    def observe(self, tokens, *, model="acc-model", extra=None):
        if self.pd_mode:
            # Observe the public admission ledger while Prefill is held. This
            # also verifies the reserved work, without relying on a debug log.
            tag = uuid4().hex
            gate = ResponseGate()
            for gateway in self.gateways[:2]:
                gateway.gates[tag] = gate
            try:
                with ThreadPoolExecutor(max_workers=1) as executor:
                    pending = executor.submit(
                        self.completion, tokens, tag=tag, model=model, extra=extra
                    )
                    try:
                        assert gate.entered.wait(15), "Prefill did not receive request"
                        selected = next(
                            gateway
                            for gateway in self.gateways[:2]
                            if tag in gateway.received
                        )
                        work = self.metric(
                            "vllm_router_pd_active_prefill_tokens", worker=selected.url
                        )
                        credit = len(tokens) - int(work)
                    finally:
                        gate.release.set()
                    result = pending.result(timeout=15)
            finally:
                for gateway in self.gateways[:2]:
                    gateway.gates.pop(tag, None)
        else:
            before = len(self.lines())
            result = self.completion(tokens, model=model, extra=extra)
            work = self.decision(
                result["worker"],
                after=before,
                input_tokens=len(tokens),
                rank=result["rank"] if self.dp else None,
            )
            credit = len(tokens) - work
        result["router_credit"] = credit
        return result, credit

    def expect(
        self, tokens, credit, *, worker=None, rank=None, model="acc-model", extra=None
    ):
        result, actual = self.observe(tokens, model=model, extra=extra)
        assert actual == credit, (result, credit)
        if worker is not None:
            assert result["worker"] == worker, result
        if rank is not None:
            assert result["rank"] == rank, result
        # This is deliberately a cold mock, never evidence of physical KV restore.
        assert result["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        return result

    def restart_router(self):
        self.router.stop()
        self.start_router(**self.router_options)
        self.master.wait_subscribed()
        self.barrier()

    def close(self):
        try:
            super().close()
        finally:
            with ExitStack() as cleanup:
                cleanup.callback(self.master.close)
                for gateway, proxy in self.retired:
                    cleanup.callback(proxy.close)
                    cleanup.callback(gateway.close)
