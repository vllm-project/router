"""Exercise transient metrics failures without starting GPU workers."""

import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests

from tests.python.e2e.function.kv_aware import (
    test_kv_aware_hybrid_prefix_cache as hybrid,
)

pytestmark = [pytest.mark.ready, pytest.mark.cpu]

_METRICS = (
    "vllm:prefix_cache_queries_total 18\n"
    "vllm:prefix_cache_hits_total 10\n"
    "vllm:spec_decode_num_drafts_total 3\n"
)


def _response(text=_METRICS, status=200):
    response = requests.Response()
    response.status_code = status
    response.url = "http://worker/metrics"
    response._content = text.encode()
    return response


def _poll(session, url, kind):
    if kind == "cache_hits":
        assert hybrid._wait_worker_cache_hits(session, url, (10, 4), 8, "probe") == 6
    else:
        hybrid._wait_for_counter_increases(
            session, url, {"vllm:spec_decode_num_drafts_total": 2}
        )


@pytest.mark.parametrize("kind", ["cache_hits", "activity"])
def test_metrics_close_then_success(kind, monkeypatch):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            calls.append(self.path)
            if len(calls) == 1:
                # Match a worker closing the connection before any response.
                self.connection.shutdown(socket.SHUT_RDWR)
                self.connection.close()
                return
            body = _METRICS.encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    monkeypatch.setattr(hybrid, "kv_aware_request_log_poll_sec", lambda: 2)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with requests.Session() as session:
            session.trust_env = False
            _poll(session, f"http://127.0.0.1:{server.server_port}", kind)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert calls == ["/metrics", "/metrics"]


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=0.0)

    def sleep(duration):
        assert duration >= 0
        clock.now += duration

    monkeypatch.setattr(
        hybrid, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep)
    )
    monkeypatch.setattr(hybrid, "kv_aware_request_log_poll_sec", lambda: 1)
    return clock


@pytest.mark.parametrize("error", [requests.ConnectionError, requests.ReadTimeout])
def test_baseline_recovers_from_transient_failure(clock, error):
    session = Mock(spec=requests.Session)
    session.get.side_effect = [error("temporary metrics failure"), _response()]
    assert hybrid._worker_cache_totals(session, "http://worker") == (18, 10)
    assert session.get.call_count == 2


@pytest.mark.parametrize("kind", ["cache_hits", "activity"])
def test_retry_uses_remaining_poll_budget(clock, kind):
    calls = []

    def get(url, *, timeout):
        calls.append(timeout)
        assert 0 < timeout <= 1 - clock.now
        if len(calls) == 1:
            # Successful read, but the request's counters have not advanced yet.
            clock.now += 0.3
            return _response(
                "vllm:prefix_cache_queries_total 10\n"
                "vllm:prefix_cache_hits_total 4\n"
                "vllm:spec_decode_num_drafts_total 2\n"
            )
        if len(calls) == 2:
            clock.now += 0.2
            raise requests.ConnectionError("keep-alive closed")
        return _response()

    session = Mock(spec=requests.Session)
    session.get.side_effect = get
    _poll(session, "http://worker", kind)
    assert len(calls) == 3
    assert clock.now < 1


@pytest.mark.parametrize("kind", ["cache_hits", "activity"])
@pytest.mark.parametrize("error", [requests.ConnectionError, requests.ReadTimeout])
def test_persistent_failure_expires_at_original_deadline(clock, kind, error):
    calls = []

    def get(url, *, timeout):
        calls.append(timeout)
        assert 0 < timeout <= 1 - clock.now
        clock.now += min(timeout, 0.4)
        raise error("worker metrics unavailable")

    session = Mock(spec=requests.Session)
    session.get.side_effect = get
    with pytest.raises(requests.Timeout, match="worker/metrics") as failure:
        _poll(session, "http://worker", kind)
    assert clock.now == pytest.approx(1)
    assert len(calls) > 1
    assert isinstance(failure.value.__cause__, error)
    assert "worker metrics unavailable" in str(failure.value)


def test_baseline_keeps_its_ten_second_request_budget(clock):
    session = Mock(spec=requests.Session)

    def get(url, *, timeout):
        clock.now += timeout
        raise requests.ReadTimeout("metrics read timed out")

    session.get.side_effect = get
    with pytest.raises(requests.Timeout):
        hybrid._worker_cache_totals(session, "http://worker")
    assert clock.now == pytest.approx(10)
    assert session.get.call_count == 1


@pytest.mark.parametrize("status", [403, 500])
def test_http_errors_are_not_retried(clock, status):
    session = Mock(spec=requests.Session)
    session.get.return_value = _response(status=status)
    with pytest.raises(requests.HTTPError):
        hybrid._worker_counters(session, "http://worker")
    assert session.get.call_count == 1


@pytest.mark.parametrize("sample", ["-1", "1.5", "nan", "bad-value"])
def test_invalid_metrics_are_not_retried(clock, sample):
    session = Mock(spec=requests.Session)
    session.get.return_value = _response(f"vllm:prefix_cache_hits_total {sample}\n")
    with pytest.raises((AssertionError, ValueError)):
        hybrid._worker_cache_totals(session, "http://worker")
    assert session.get.call_count == 1


def test_missing_metrics_are_not_retried(clock):
    session = Mock(spec=requests.Session)
    session.get.return_value = _response("# no cache counters\n")
    with pytest.raises(AssertionError, match="missing vllm:prefix_cache_queries"):
        hybrid._worker_cache_totals(session, "http://worker")
    assert session.get.call_count == 1
