"""Publish worker KV events with controllable delivery to the Router.

One thread owns all ZMQ sockets. Test threads submit commands to that thread.
Payloads are preserved byte-for-byte. Empty batches add sequence gaps without
changing the simulated worker cache.
"""

from __future__ import annotations

import heapq
import itertools
import queue
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from uuid import uuid4

import msgpack
import zmq


def empty_batch() -> bytes:
    return msgpack.packb([time.time(), [], 0], use_bin_type=True)


def batch_events(payload: bytes) -> list[dict]:
    return msgpack.unpackb(payload, raw=False)[1]


@dataclass(frozen=True)
class ReplayRequest:
    identity: bytes
    start: int
    received_at: float
    topic: bytes


class KvEventProxy:
    def __init__(self, native_endpoint: str | None = None):
        self.native_endpoint = native_endpoint
        self.topic = f"acc/{uuid4().hex}".encode()
        self.commands: queue.Queue = queue.Queue()
        self.ready: Future = Future()
        self.subscribed = threading.Event()
        self.stopping = threading.Event()
        self.error: BaseException | None = None
        self.history: dict[int, bytes] = {}
        self.worker_sequences: list[int] = []
        self.requests: list[ReplayRequest] = []
        self.pending: set[ReplayRequest] = set()
        self.scheduled: list[tuple] = []
        self.order = itertools.count()
        self.next_sequence = 0
        self.forward_worker = True
        self.automatic_replay = True
        self.keep_live = False
        self.next_live_heartbeat = 0.0
        self.pause_requested: Future | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        self.endpoint, self.replay_endpoint = self.ready.result(timeout=10)

    def _run(self):
        context = zmq.Context()
        native = context.socket(zmq.SUB)
        publisher = context.socket(zmq.XPUB)
        replay = context.socket(zmq.ROUTER)
        sockets = [native, publisher, replay]
        try:
            for socket in sockets:
                socket.setsockopt(zmq.LINGER, 0)
                socket.setsockopt(zmq.SNDHWM, 32768)
                socket.setsockopt(zmq.RCVHWM, 32768)
            native.setsockopt(zmq.SUBSCRIBE, b"")
            if self.native_endpoint is not None:
                native.connect(self.native_endpoint)
            publisher.setsockopt(zmq.XPUB_VERBOSE, 1)
            publisher.bind_to_random_port("tcp://127.0.0.1")
            replay.bind_to_random_port("tcp://127.0.0.1")
            self.publisher = publisher
            self.replay = replay
            self.ready.set_result(
                (publisher.last_endpoint.decode(), replay.last_endpoint.decode())
            )
            while not self.stopping.is_set():
                self._commands()
                if self.publisher is not None:
                    while self.publisher.poll(0):
                        subscription = self.publisher.recv()
                        if subscription == b"\x01" + self.topic:
                            self.subscribed.set()
                for _ in range(128):
                    if not native.poll(0):
                        break
                    frames = native.recv_multipart()
                    if len(frames) != 3:
                        raise AssertionError(
                            f"Unexpected native KV frame count: {len(frames)}"
                        )
                    self._record_worker_batch(frames[2])
                while replay.poll(0):
                    identity, envelope, start = replay.recv_multipart()
                    if envelope or len(start) != 8:
                        raise AssertionError("Malformed Router replay request")
                    request = ReplayRequest(
                        identity,
                        int.from_bytes(start, "big", signed=True),
                        time.monotonic(),
                        self.topic,
                    )
                    self.requests.append(request)
                    self.pending.add(request)
                    if self.automatic_replay:
                        self._reply(request, None, True, 0)
                        if self.pause_requested is not None:
                            self.automatic_replay = False
                            self.forward_worker = False
                            self.pause_requested.set_result(None)
                            self.pause_requested = None
                now = time.monotonic()
                if self.keep_live and now >= self.next_live_heartbeat:
                    self._append(empty_batch(), True)
                    self.next_live_heartbeat = now + 0.1
                while self.scheduled and self.scheduled[0][0] <= now:
                    _, _, frames = heapq.heappop(self.scheduled)
                    replay.send_multipart(frames)
                self.stopping.wait(0.001)
        except BaseException as error:
            self.error = error
            if not self.ready.done():
                self.ready.set_exception(error)
        finally:
            if getattr(self, "publisher", None) is not None:
                self.publisher.close()
            native.close()
            replay.close()
            context.term()

    def _commands(self):
        while True:
            try:
                function, result = self.commands.get_nowait()
            except queue.Empty:
                return
            try:
                result.set_result(function())
            except BaseException as error:
                result.set_exception(error)

    def call(self, function):
        if self.error is not None:
            raise RuntimeError("KV event proxy stopped") from self.error
        result: Future = Future()
        self.commands.put((function, result))
        return result.result(timeout=15)

    def _append(self, payload: bytes, live: bool) -> int:
        sequence = self.next_sequence
        self.next_sequence += 1
        self.history[sequence] = payload
        if live:
            self._emit(sequence, payload)
        return sequence

    def _emit(self, sequence: int, payload: bytes):
        if self.publisher is None:
            return
        self.publisher.send_multipart(
            [self.topic, sequence.to_bytes(8, "big", signed=True), payload]
        )

    def append_empty(self, *, count: int = 1, live: bool = True) -> list[int]:
        def append():
            return [self._append(empty_batch(), live) for _ in range(count)]

        return self.call(append)

    def inject_gap(self, *, count=2):
        """Record the cursor and publish one gap in a single socket-owner command."""

        def inject():
            assert not self.automatic_replay, "Pause replay before injecting a gap"
            self.keep_live = False
            before = len(self.requests)
            missing = [self._append(empty_batch(), False) for _ in range(count)]
            trigger = self._append(empty_batch(), True)
            return missing, trigger, before

        return self.call(inject)

    def keep_live_until_gap(self):
        """Prevent the idle timer from racing the test's next live-gap injection."""

        def start():
            self.keep_live = True
            self.next_live_heartbeat = time.monotonic()

        self.call(start)

    def _record_worker_batch(self, payload):
        sequence = self._append(payload, self.forward_worker)
        self.worker_sequences.append(sequence)
        return sequence

    def publish_worker_events(self, events, *, rank=0):
        payload = msgpack.packb([time.time(), events, rank], use_bin_type=True)
        return self.call(lambda: self._record_worker_batch(payload))

    def emit(self, sequence: int, payload: bytes | None = None, *, copies: int = 1):
        def publish():
            body = self.history[sequence] if payload is None else payload
            for _ in range(copies):
                self._emit(sequence, body)

        self.call(publish)

    def emit_raw(self, frames):
        """Inject a deliberately malformed live message on the socket owner."""
        self.call(lambda: self.publisher.send_multipart(frames))

    def reply_raw(self, request, frames):
        """Frames exclude the ROUTER identity, which is supplied here."""
        self.call(lambda: self.replay.send_multipart([request.identity, *frames]))

    def snapshot(self) -> dict[int, bytes]:
        return self.call(lambda: dict(self.history))

    def last_sequence(self) -> int:
        return self.call(lambda: self.next_sequence - 1)

    def events_after(self, sequence: int) -> dict[int, bytes]:
        return self.call(
            lambda: {
                seq: self.history[seq]
                for seq in self.worker_sequences
                if seq > sequence and seq in self.history
            }
        )

    def pause(self):
        def pause_delivery():
            self.automatic_replay = False
            self.forward_worker = False

        self.call(pause_delivery)

    def pause_at_idle(self):
        """Finish the next periodic catch-up before arming a live-gap fault."""
        completed: Future = Future()

        def arm():
            if not self.automatic_replay:
                completed.set_result(None)
            else:
                self.pause_requested = completed

        self.call(arm)
        completed.result(timeout=10)

    def request(
        self, start: int, *, after: int = 0, timeout: float = 15
    ) -> ReplayRequest:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            found = self.call(
                lambda: next(
                    (r for r in self.requests[after:] if r.start == start), None
                )
            )
            if found is not None:
                return found
            time.sleep(0.01)
        seen = self.call(lambda: [r.start for r in self.requests[after:]])
        raise AssertionError(f"No replay from {start}; observed starts={seen}")

    def request_count(self) -> int:
        return self.call(lambda: len(self.requests))

    def _reply(self, request, batches, eof, interval):
        if batches is None:
            batches = [
                (seq, payload)
                for seq, payload in self.history.items()
                if seq >= request.start
            ]
        deadline = time.monotonic()
        for sequence, payload in batches:
            deadline += interval
            frames = [
                request.identity,
                b"",
                request.topic,
                sequence.to_bytes(8, "big", signed=True),
                payload,
            ]
            heapq.heappush(self.scheduled, (deadline, next(self.order), frames))
        if eof:
            frames = [request.identity, b"", b"", b"\xff" * 8, b""]
            heapq.heappush(self.scheduled, (deadline, next(self.order), frames))
            self.pending.discard(request)

    def reply(self, request, batches=None, *, eof=True, interval=0):
        self.call(lambda: self._reply(request, batches, eof, interval))

    def resume(self):
        def resume_delivery():
            self.automatic_replay = True
            self.forward_worker = True
            for request in list(self.pending):
                self._reply(request, None, True, 0)

        self.call(resume_delivery)

    def truncate_before(self, sequence: int):
        def truncate():
            self.history = {
                seq: body for seq, body in self.history.items() if seq >= sequence
            }

        self.call(truncate)

    def disconnect_live(self):
        def disconnect():
            self.publisher.close()
            self.publisher = None
            self.subscribed.clear()

        self.call(disconnect)

    def reconnect_live(self):
        def reconnect():
            publisher = self.replay.context.socket(zmq.XPUB)
            publisher.setsockopt(zmq.LINGER, 0)
            publisher.setsockopt(zmq.SNDHWM, 32768)
            publisher.setsockopt(zmq.RCVHWM, 32768)
            publisher.setsockopt(zmq.XPUB_VERBOSE, 1)
            publisher.bind(self.endpoint)
            self.publisher = publisher

        self.call(reconnect)

    def new_epoch(self):
        def reset():
            self.topic = f"acc/{uuid4().hex}".encode()
            self.history.clear()
            self.worker_sequences.clear()
            self.next_sequence = 0
            self.scheduled.clear()
            self.pending.clear()
            self.requests.clear()
            self.forward_worker = True
            self.automatic_replay = True
            self.keep_live = False
            self.subscribed.clear()

        self.call(reset)

    def source(self, *, rank=0, replay=True):
        source = {
            str(rank): {
                "endpoint": self.endpoint,
                "replay_endpoint": self.replay_endpoint,
                "topic": self.topic.decode(),
                "publisher": "zmq",
                "encoding": "msgpack",
                "schema_version": 1,
                "enable_kv_cache_events": True,
                "hwm": 32768,
            }
        }
        if not replay:
            source[str(rank)].pop("replay_endpoint")
        return source

    def close(self):
        self.stopping.set()
        self.thread.join(timeout=10)
        if self.thread.is_alive():
            raise AssertionError("KV event proxy did not stop")
        if self.error is not None:
            raise RuntimeError("KV event proxy failed") from self.error
