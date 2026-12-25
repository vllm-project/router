"""Regression checks for acceptance-test waits and Router metrics polling."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
from types import SimpleNamespace
import urllib.request
from unittest.mock import Mock

import pytest
import requests

from tests.python.e2e.helpers import kv_runtime as runtime
from tests.python.helpers import process


pytestmark = [pytest.mark.ready, pytest.mark.cpu]


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=0.0)

    def advance(seconds):
        clock.now += seconds

    clock.monotonic = lambda: clock.now
    clock.sleep = advance
    monkeypatch.setattr(runtime, "time", clock)
    return clock


@pytest.fixture
def metric_case(tmp_path):
    case = runtime.Scenario(tmp_path)
    case.metrics_url = "http://127.0.0.1:1/metrics"
    return case


def metric_response(value=0, *, status=200):
    response = requests.Response()
    response.status_code = status
    response.url = "http://127.0.0.1:1/metrics"
    response._content = f'acc_load{{worker="A"}} {value}\n'.encode()
    return response


def mock_metrics_get(monkeypatch, get):
    monkeypatch.setattr(
        runtime.requests.Session,
        "get",
        lambda _session, *args, **kwargs: get(*args, **kwargs),
    )


@pytest.mark.parametrize(
    ("probe", "proxy_variable"),
    [
        ("metrics", "HTTP_PROXY"),
        ("metrics", "ALL_PROXY"),
        ("readiness", "HTTP_PROXY"),
        ("remote-readiness", "HTTP_PROXY"),
    ],
)
def test_http_probes_respect_proxy_scope(
    metric_case, monkeypatch, probe, proxy_variable
):
    paths = []
    expected_path = "/metrics" if probe == "metrics" else "/health"
    if probe == "remote-readiness":
        expected_path = "http://router-readiness.invalid/health"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            paths.append(self.path)
            # A proxy receives an absolute URL; a direct probe uses just the path.
            expected = self.path == expected_path
            body = metric_response(3).content if expected else b"unexpected proxy"
            self.send_response(200 if expected else 503)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        endpoint = f"http://127.0.0.1:{server.server_port}"
        metric_case.metrics_url = endpoint + "/metrics"
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
            monkeypatch.delenv(key, raising=False)
            monkeypatch.delenv(key.lower(), raising=False)
        monkeypatch.setenv(proxy_variable, endpoint)
        monkeypatch.setenv("NO_PROXY", "")
        monkeypatch.setenv("no_proxy", "")
        monkeypatch.setattr(urllib.request, "_opener", None)
        try:
            if probe == "metrics":
                assert runtime.wait_for(
                    lambda: metric_case.metric("acc_load", worker="A") == 3,
                    "loopback metrics without the runner proxy",
                    timeout=1,
                )
            else:
                process.wait_http(
                    expected_path
                    if probe == "remote-readiness"
                    else endpoint + expected_path,
                    1,
                    SimpleNamespace(poll=lambda: None),
                    "router",
                    prefix="acc",
                    interval=0.01,
                )
            assert paths == [expected_path]
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_wait_for_does_not_accept_empty_observations(clock):
    observations = iter((None, False, 0, [], {}, "", 7))
    assert runtime.wait_for(lambda: next(observations), "new Store") == 7


def test_wait_for_does_not_retry_failed_assertions(clock):
    def too_many_replays():
        raise AssertionError("Unexpected fourth replay attempt")

    with pytest.raises(AssertionError, match="fourth replay"):
        runtime.wait_for(too_many_replays, "exactly three attempts")
    assert clock.now == 0


@pytest.mark.parametrize("late_by", [0, 0.01], ids=["on_deadline", "after_deadline"])
def test_wait_for_rejects_late_success(clock, late_by):
    def late_success():
        clock.sleep(1 + late_by)
        return True

    predicate = Mock(side_effect=late_success)
    with pytest.raises(AssertionError, match="Timed out waiting for late result"):
        runtime.wait_for(predicate, "late result", timeout=1)
    assert predicate.call_count == 1
    assert runtime._WAIT_DEADLINE.get() is None


@pytest.mark.parametrize("failure", ["connection", "timeout", "chunked", "503"])
def test_metrics_retry_without_falsely_reporting_idle(
    metric_case, clock, monkeypatch, failure
):
    first = {
        "connection": requests.ConnectionError("connection reset"),
        "timeout": requests.Timeout("temporary scrape timeout"),
        "chunked": requests.exceptions.ChunkedEncodingError("response interrupted"),
        "503": metric_response(status=503),
    }[failure]
    get = Mock(side_effect=[first, metric_response(2), metric_response(0)])
    mock_metrics_get(monkeypatch, get)

    assert runtime.wait_for(
        lambda: metric_case.metric("acc_load", worker="A") == 0,
        "confirmed idle worker",
        timeout=1,
    )
    assert get.call_count == 3, "Only a successful zero-valued scrape proves idle"


@pytest.mark.parametrize("wait_timeout", [None, 0.12], ids=["direct", "enclosing_wait"])
def test_metrics_fail_within_the_original_deadline(
    metric_case, clock, monkeypatch, wait_timeout
):
    def disconnected(*args, timeout):
        clock.sleep(min(1, timeout))
        raise requests.ConnectionError("metrics still unavailable")

    mock_metrics_get(monkeypatch, disconnected)
    with pytest.raises(
        AssertionError, match="Timed out querying Router metric"
    ) as error:
        if wait_timeout is None:
            metric_case.metric("acc_load")
        else:
            runtime.wait_for(
                lambda: metric_case.metric("acc_load") == 0,
                "idle worker",
                timeout=wait_timeout,
            )
    assert clock.now == pytest.approx(10 if wait_timeout is None else wait_timeout)
    assert isinstance(error.value.__cause__, requests.ConnectionError)
    # A failed wait must not leak its deadline into the next independent scrape.
    mock_metrics_get(monkeypatch, Mock(return_value=metric_response(3)))
    assert metric_case.metric("acc_load") == 3


@pytest.mark.parametrize("wait_timeout", [None, 0.12], ids=["direct", "enclosing_wait"])
@pytest.mark.parametrize("phase", ["response", "parsing"])
@pytest.mark.parametrize("late_by", [0, 0.01], ids=["on_deadline", "after_deadline"])
def test_metrics_reject_late_success(
    metric_case, clock, monkeypatch, wait_timeout, phase, late_by
):
    budget = 10 if wait_timeout is None else wait_timeout
    parser = runtime.text_string_to_metric_families

    def scrape(*args, timeout):
        assert timeout == pytest.approx(budget)
        if phase == "response":
            clock.sleep(budget + late_by)
        return metric_response(0)

    def parse(text):
        yield from parser(text)
        if phase == "parsing":
            clock.sleep(budget + late_by)

    get = Mock(side_effect=scrape)
    mock_metrics_get(monkeypatch, get)
    monkeypatch.setattr(runtime, "text_string_to_metric_families", parse)
    with pytest.raises(AssertionError, match="Timed out querying Router metric"):
        if wait_timeout is None:
            metric_case.metric("acc_load", worker="A")
        else:
            runtime.wait_for(
                lambda: metric_case.metric("acc_load", worker="A") == 0,
                "idle worker",
                timeout=wait_timeout,
            )
    assert get.call_count == 1, "A late successful scrape must not start a new budget"
    assert clock.now == pytest.approx(budget + late_by)
    assert runtime._WAIT_DEADLINE.get() is None
    mock_metrics_get(monkeypatch, Mock(return_value=metric_response(3)))
    monkeypatch.setattr(runtime, "text_string_to_metric_families", parser)
    assert metric_case.metric("acc_load", worker="A") == 3


def test_metrics_do_not_retry_permanent_http_errors(metric_case, clock, monkeypatch):
    get = Mock(return_value=metric_response(status=404))
    mock_metrics_get(monkeypatch, get)
    with pytest.raises(requests.HTTPError):
        metric_case.metric("acc_load")
    assert get.call_count == 1
    assert clock.now == 0
