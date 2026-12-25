"""CPU checks for the transport used by the mock-worker acceptance tests."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import pytest


pytestmark = [pytest.mark.ready, pytest.mark.cpu]


@pytest.fixture
def proxy_transport():
    import zmq

    from tests.python.e2e.helpers.kv_events import KvEventProxy

    context = zmq.Context()
    native = context.socket(zmq.XPUB)
    native.setsockopt(zmq.LINGER, 0)
    native.bind_to_random_port("tcp://127.0.0.1")
    proxy = KvEventProxy(native.last_endpoint.decode())
    subscriber = context.socket(zmq.SUB)
    subscriber.setsockopt(zmq.LINGER, 0)
    subscriber.setsockopt(zmq.SUBSCRIBE, proxy.topic)
    subscriber.connect(proxy.endpoint)
    dealer = context.socket(zmq.DEALER)
    dealer.setsockopt(zmq.LINGER, 0)
    dealer.connect(proxy.replay_endpoint)
    try:
        assert native.poll(5000), "Proxy did not subscribe to native publisher"
        assert native.recv() == b"\x01"
        assert proxy.subscribed.wait(5)
        yield native, proxy, subscriber, dealer
    finally:
        subscriber.close()
        dealer.close()
        proxy.close()
        native.close()
        context.term()


def _receive(socket):
    assert socket.poll(5000), "Expected ZMQ frames were not received"
    return socket.recv_multipart()


def test_native_payload_survives_forwarding_and_replay(proxy_transport):
    from tests.python.e2e.helpers.kv_events import empty_batch

    native, proxy, subscriber, dealer = proxy_transport
    payload = empty_batch()
    native.send_multipart([b"native-topic", (19).to_bytes(8, "big"), payload])
    assert _receive(subscriber) == [proxy.topic, (0).to_bytes(8, "big"), payload]
    dealer.send_multipart([b"", (0).to_bytes(8, "big")])
    assert _receive(dealer) == [b"", proxy.topic, (0).to_bytes(8, "big"), payload]
    assert _receive(dealer) == [b"", b"", b"\xff" * 8, b""]
    assert proxy.events_after(-1) == {0: payload}


def test_manual_early_eof_and_remaining_cursor(proxy_transport):
    _, proxy, subscriber, dealer = proxy_transport
    proxy.pause()
    missing = proxy.append_empty(count=2, live=False)
    trigger = proxy.append_empty()[0]
    assert int.from_bytes(_receive(subscriber)[1], "big") == trigger
    dealer.send_multipart([b"", missing[0].to_bytes(8, "big")])
    request = proxy.request(missing[0])
    proxy.reply(request, [(missing[0], proxy.snapshot()[missing[0]])])
    assert int.from_bytes(_receive(dealer)[2], "big") == missing[0]
    assert _receive(dealer)[2] == b"\xff" * 8
    dealer.send_multipart([b"", missing[1].to_bytes(8, "big")])
    retry = proxy.request(missing[1])
    proxy.reply(retry)
    assert int.from_bytes(_receive(dealer)[2], "big") == missing[1]
    assert int.from_bytes(_receive(dealer)[2], "big") == trigger
    assert _receive(dealer)[2] == b"\xff" * 8


def test_live_reconnect_keeps_replay_endpoint_working(proxy_transport):
    import zmq
    from zmq.utils.monitor import recv_monitor_message

    _, proxy, subscriber, dealer = proxy_transport
    monitor = subscriber.get_monitor_socket(events=zmq.EVENT_DISCONNECTED)
    monitor.setsockopt(zmq.LINGER, 0)
    proxy.pause()
    dealer.send_multipart([b"", (0).to_bytes(8, "big")])
    request = proxy.request(0)
    proxy.disconnect_live()
    assert monitor.poll(5000), "Subscriber did not observe the closed publisher"
    assert recv_monitor_message(monitor)["event"] == zmq.EVENT_DISCONNECTED
    monitor.close()
    proxy.reconnect_live()
    # Router rebuilds its SUB connection after a publisher disconnect.
    subscriber.disconnect(proxy.endpoint)
    subscriber.connect(proxy.endpoint)
    assert proxy.subscribed.wait(5)
    seq = proxy.append_empty()[0]
    assert int.from_bytes(_receive(subscriber)[1], "big") == seq
    started = time.monotonic()
    proxy.reply(request, interval=0.1)
    assert int.from_bytes(_receive(dealer)[2], "big") == seq
    assert time.monotonic() - started >= 0.08
    assert _receive(dealer)[2] == b"\xff" * 8


def test_idle_boundary_arms_manual_replay(proxy_transport):
    _, proxy, _, dealer = proxy_transport
    with ThreadPoolExecutor(max_workers=1) as executor:
        paused = executor.submit(proxy.pause_at_idle)
        deadline = time.monotonic() + 5
        while not proxy.call(lambda: proxy.pause_requested is not None):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        dealer.send_multipart([b"", (0).to_bytes(8, "big")])
        assert _receive(dealer)[2] == b"\xff" * 8
        paused.result(timeout=5)
    proxy.append_empty(live=False)
    before = proxy.request_count()
    dealer.send_multipart([b"", (0).to_bytes(8, "big")])
    request = proxy.request(0, after=before)
    assert not dealer.poll(50), "Paused replay replied automatically"
    proxy.reply(request)
    assert int.from_bytes(_receive(dealer)[2], "big") == 0
    assert _receive(dealer)[2] == b"\xff" * 8


def test_late_reply_retains_original_publisher_topic(proxy_transport):
    from tests.python.e2e.helpers.kv_events import empty_batch

    _, proxy, _, dealer = proxy_transport
    proxy.pause()
    old_topic = proxy.topic
    dealer.send_multipart([b"", (0).to_bytes(8, "big")])
    request = proxy.request(0)
    proxy.new_epoch()
    assert proxy.topic != old_topic
    payload = empty_batch()
    proxy.reply(request, [(0, payload)])
    assert _receive(dealer) == [b"", old_topic, (0).to_bytes(8, "big"), payload]
    assert _receive(dealer)[2] == b"\xff" * 8
