"""A healthy service on somebody else's port must not satisfy a new launch."""

import subprocess
import sys
from contextlib import contextmanager

import psutil
import pytest

from tests.python.e2e.function.helpers import launch

pytestmark = [pytest.mark.ready, pytest.mark.cpu]

_SERVER = """
from http.server import BaseHTTPRequestHandler, HTTPServer
import sys
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
    def log_message(self, *args):
        pass
HTTPServer(('127.0.0.1', int(sys.argv[1])), Handler).serve_forever()
"""


@contextmanager
def _process(code, *args):
    proc = subprocess.Popen([sys.executable, "-c", code, *map(str, args)])
    try:
        yield proc
    finally:
        children = (
            psutil.Process(proc.pid).children(recursive=True)
            if proc.poll() is None
            else []
        )
        for child in reversed(children):
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=10)
        psutil.wait_procs(children, timeout=10)


@pytest.mark.parametrize("wait", [launch.wait_worker_health, launch.wait_router_health])
@pytest.mark.parametrize("descendant", [False, True])
def test_health_accepts_own_listener(wait, descendant):
    with launch.reserve_available_ports(1) as (port,):
        code = _SERVER
        if descendant:
            code = (
                "import subprocess, sys; "
                f"sys.exit(subprocess.call([sys.executable, '-c', {_SERVER!r}, sys.argv[1]]))"
            )
        with _process(code, port) as proc:
            wait(f"http://127.0.0.1:{port}", timeout=10, proc=proc)


@pytest.mark.parametrize("wait", [launch.wait_worker_health, launch.wait_router_health])
def test_foreign_http_200_does_not_satisfy_delayed_binder(wait):
    with launch.reserve_available_ports(1) as (port,):
        url = f"http://127.0.0.1:{port}"
        with _process(_SERVER, port) as foreign:
            wait(url, timeout=10, proc=foreign)
            with _process("import time; time.sleep(30)") as delayed:
                with pytest.raises(TimeoutError, match=f"owned by PID {delayed.pid}"):
                    wait(url, timeout=0.2, proc=delayed)


@pytest.mark.parametrize("wait", [launch.wait_worker_health, launch.wait_router_health])
def test_exited_process_fails_before_health_request(wait):
    with _process("raise SystemExit(7)") as proc:
        proc.wait(timeout=10)
        with pytest.raises(TimeoutError, match="exited with code 7"):
            wait("http://127.0.0.1:1", timeout=10, proc=proc)
