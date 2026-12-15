"""Mooncake Store shadow observer: router binary -> one Store-style ZMQ publisher.

Run after `cargo build --bin vllm-router` and `pip install -e '.[dev]'`:
    pytest tests/python/integration/test_mooncake_shadow.py -v

The publisher replays the frames recorded from Mooncake's KVEventPublisher in
tests/rust/fixtures, so these cases cover the router's startup wiring, the
observer task and its reconnect path, and the exported metrics.
"""

import time
from pathlib import Path

import msgpack
import pytest
import requests
import zmq

pytestmark = [pytest.mark.ready, pytest.mark.cpu]

ENDPOINT_VAR = "VLLM_ROUTER_MOONCAKE_SHADOW_ENDPOINT"
FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "rust"
    / "fixtures"
    / "mooncake_store_frames.msgpack"
)
CPU = 'vllm_router_mooncake_shadow_copies{medium="cpu"}'
DISK = 'vllm_router_mooncake_shadow_copies{medium="disk"}'
STATE = "vllm_router_mooncake_shadow_state"


def shadow_metrics(router):
    text = requests.get(
        f"http://127.0.0.1:{router.prometheus_port}/metrics", timeout=5
    ).text
    return {
        name: float(value)
        for name, value in (
            line.rsplit(" ", 1)
            for line in text.splitlines()
            if line.startswith("vllm_router_mooncake_shadow_")
        )
    }


def wait_metrics(router, expected, timeout=10):
    deadline = time.monotonic() + timeout
    while True:
        seen = shadow_metrics(router)
        if all(seen.get(name) == value for name, value in expected.items()):
            return seen
        if time.monotonic() > deadline:
            raise AssertionError(f"expected {expected}, last saw {seen}")
        time.sleep(0.05)


@pytest.fixture
def publisher():
    context = zmq.Context()
    socket = context.socket(zmq.XPUB)
    socket.setsockopt(zmq.LINGER, 0)
    port = socket.bind_to_random_port("tcp://127.0.0.1")
    try:
        yield socket, f"tcp://127.0.0.1:{port}"
    finally:
        socket.close()
        context.term()


def start(router_manager, kv_st_runtime, mock_worker, endpoint, **env):
    _, url, _ = mock_worker
    return router_manager.start_router(
        worker_urls=[url],
        router_bin=str(kv_st_runtime[1]),
        env={ENDPOINT_VAR: endpoint, "NO_PROXY": "127.0.0.1,localhost", **env},
    )


def test_metrics_follow_a_store_publisher(
    publisher, router_manager, kv_st_runtime, mock_worker
):
    socket, endpoint = publisher
    router = start(
        router_manager,
        kv_st_runtime,
        mock_worker,
        endpoint,
        VLLM_ROUTER_MOONCAKE_SHADOW_MAX_COPIES="100",
    )
    assert socket.poll(10_000), "the router never subscribed"
    assert socket.recv() == b"\x01"
    wait_metrics(
        router, {STATE: 0, CPU: 0, "vllm_router_mooncake_shadow_capacity": 100}
    )

    frames = msgpack.unpackb(FIXTURE.read_bytes(), raw=True)
    expected = [(1, 1), (0, 1), (1, 1), (1, 0)]
    assert len(frames) == len(expected)
    for (topic, sequence, payload), (cpu, disk) in zip(frames, expected):
        socket.send_multipart([topic, sequence, payload])
        seen = wait_metrics(
            router,
            {
                STATE: 1,
                CPU: cpu,
                DISK: disk,
                "vllm_router_mooncake_shadow_sequence": int.from_bytes(sequence, "big"),
            },
        )
    assert seen["vllm_router_mooncake_shadow_events_total"] > 0
    assert seen["vllm_router_mooncake_shadow_last_batch_timestamp_seconds"] > 0

    # The master goes away: the view is dropped instead of staying at state 1.
    socket.close()
    wait_metrics(
        router,
        {
            STATE: 2,
            CPU: 0,
            DISK: 0,
            'vllm_router_mooncake_shadow_invalidations_total{reason="disconnect"}': 1,
        },
    )


def test_empty_endpoint_leaves_the_observer_off(
    router_manager, kv_st_runtime, mock_worker
):
    router = start(router_manager, kv_st_runtime, mock_worker, "")
    assert STATE not in shadow_metrics(router)


@pytest.mark.parametrize("endpoint", ["not-a-url", "http://127.0.0.1:9"])
def test_malformed_endpoint_stops_startup_and_names_the_variable(
    router_manager, kv_st_runtime, mock_worker, endpoint
):
    with pytest.raises(RuntimeError, match=f"Error: {ENDPOINT_VAR}="):
        start(router_manager, kv_st_runtime, mock_worker, endpoint)
