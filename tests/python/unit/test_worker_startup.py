"""CPU checks for shared batch readiness and multi-worker startup ownership."""

import io
import os
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from tests.python.helpers import process as process_helpers
from tests.python.helpers.process import (
    launch_process,
    launch_worker,
    launch_vllm_rs_worker,
    reserve_port,
    wait_workers_ready,
)
from tests.python.helpers.worker_manager import MockWorkerManager

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


@pytest.mark.skipif(os.name != "posix", reason="POSIX socket reuse semantics")
def test_listener_reservation_reuses_time_wait_without_allowing_a_second_binder():
    holders = []
    try:
        port = reserve_port(holders, listen=True)
        with socket.create_connection(("127.0.0.1", port), timeout=5) as client:
            with holders[0].accept()[0] as accepted:
                accepted.shutdown(socket.SHUT_WR)
                assert client.recv(1) == b""
        holders[0].close()
        reserve_port(holders, port=port, listen=True)
        with socket.socket() as competitor:
            competitor.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            with pytest.raises(OSError):
                competitor.bind(("127.0.0.1", port))
    finally:
        for holder in holders:
            holder.close()


@pytest.mark.skipif(os.name != "posix", reason="POSIX executable help probe")
def test_listener_capability_probe_uses_the_worker_environment(tmp_path):
    executable = tmp_path / "vllm-rs"
    executable.write_text(
        '#!/bin/sh\n[ "$WORKER_PROBE_LIBRARY" = ready ] || exit 47\n'
        'echo "--listen-fd --grpc-listen-fd"\n',
        encoding="utf-8",
    )
    executable.chmod(0o700)
    env = os.environ | {"WORKER_PROBE_LIBRARY": "ready"}
    assert process_helpers._supports_listener_fds(
        str(executable), tuple(sorted(env.items()))
    )
    env["WORKER_PROBE_LIBRARY"] = "missing"
    with pytest.raises(subprocess.CalledProcessError):
        process_helpers._supports_listener_fds(
            str(executable), tuple(sorted(env.items()))
        )


@pytest.mark.skipif(os.name != "posix", reason="POSIX inherited file descriptors")
def test_worker_handoff_holds_both_ports_until_child_exit(tmp_path, monkeypatch):
    script = tmp_path / "worker.py"
    script.write_text(
        """import argparse, os, socket
p = argparse.ArgumentParser()
p.add_argument('--listen-fd', type=int)
p.add_argument('--grpc-listen-fd', type=int)
p.add_argument('--control')
p.add_argument('--unrelated-fd', type=int)
p.add_argument('--unrelated-inode', type=int)
a, tail = p.parse_known_args()
assert tail == ['--', '--port', '123']
try:
    assert os.fstat(a.unrelated_fd).st_ino != a.unrelated_inode
except OSError:
    pass
sockets = [socket.socket(fileno=fd) for fd in (a.listen_fd, a.grpc_listen_fd)]
with socket.socket(socket.AF_UNIX) as control:
    control.connect(a.control)
    control.sendall(b'R')
    assert control.recv(1) == b'L'
    for listener in sockets:
        listener.listen()
    control.sendall(b'L')
    for listener in sockets:
        with listener.accept()[0] as connection:
            connection.sendall(b'ok')
            assert connection.recv(1) == b''
    assert control.recv(1) == b'X'
""",
        encoding="utf-8",
    )
    holders = []
    ports = [reserve_port(holders) for _ in range(2)]
    reserve_port(holders)
    monkeypatch.setattr(process_helpers, "_supports_listener_fds", lambda *_: True)
    control_path = str(tmp_path / "control.sock")
    running = None
    with socket.socket(socket.AF_UNIX) as control:
        control.settimeout(10)
        control.bind(control_path)
        control.listen()
        try:
            running = launch_vllm_rs_worker(
                [
                    sys.executable,
                    str(script),
                    "--port",
                    str(ports[0]),
                    "--grpc-port",
                    str(ports[1]),
                    "--control",
                    control_path,
                    "--unrelated-fd",
                    str(holders[2].fileno()),
                    "--unrelated-inode",
                    str(os.fstat(holders[2].fileno()).st_ino),
                    "--",
                    "--port",
                    "123",
                ],
                http_socket=holders[0],
                grpc_socket=holders[1],
            )
            assert all(holder.fileno() == -1 for holder in holders[:2])
            assert holders[2].fileno() != -1
            with control.accept()[0] as connection:
                connection.settimeout(10)
                assert connection.recv(1) == b"R"
                for port in ports:
                    with socket.socket() as competitor:
                        with pytest.raises(OSError):
                            competitor.bind(("127.0.0.1", port))
                connection.sendall(b"L")
                assert connection.recv(1) == b"L"
                for port in ports:
                    with socket.create_connection(
                        ("127.0.0.1", port), timeout=10
                    ) as client:
                        assert client.recv(2) == b"ok"
                connection.sendall(b"X")
            assert running.proc.wait(timeout=10) == 0
        finally:
            if running is not None:
                running.stop()
            for holder in holders:
                holder.close()
    for port in ports:
        with socket.socket() as rebound:
            rebound.bind(("127.0.0.1", port))


@pytest.mark.parametrize("supported", [False, True])
def test_handoff_spawn_failure_releases_both_reservations(monkeypatch, supported):
    holders = []
    ports = [reserve_port(holders) for _ in range(2)]
    monkeypatch.setattr(process_helpers, "_supports_listener_fds", lambda *_: supported)

    def fail(*args, **kwargs):
        raise OSError("spawn failed")

    monkeypatch.setattr(subprocess, "Popen", fail)
    with pytest.raises(OSError, match="spawn failed"):
        launch_vllm_rs_worker(
            [
                "vllm-rs",
                "serve",
                "model",
                "--port",
                str(ports[0]),
                "--grpc-port",
                str(ports[1]),
            ],
            http_socket=holders[0],
            grpc_socket=holders[1],
        )
    for port in ports:
        with socket.socket() as rebound:
            rebound.bind(("127.0.0.1", port))


def test_readiness_uses_one_deadline_for_the_whole_group(monkeypatch):
    clock = SimpleNamespace(now=0.0)

    def sleep(seconds):
        clock.now += seconds

    def health(url):
        return url.endswith("first/health") and clock.now >= 0.5

    monkeypatch.setattr(time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(time, "sleep", sleep)
    monkeypatch.setattr(process_helpers, "_http_ok", health)
    process = SimpleNamespace(returncode=None, poll=lambda: None)
    with pytest.raises(TimeoutError, match="second"):
        wait_workers_ready(
            [
                ("http://test/first/health", process, "first"),
                ("http://test/second/health", process, "second"),
            ],
            1,
            prefix="test",
            interval=0.25,
        )
    assert clock.now == 1


def test_readiness_detects_later_worker_exit_before_waiting(monkeypatch):
    def unexpected_probe(*args, **kwargs):
        pytest.fail("a worker already exited; do not wait for another worker's HTTP")

    monkeypatch.setattr(process_helpers, "_http_ok", unexpected_probe)
    healthy = SimpleNamespace(returncode=None, poll=lambda: None)
    exited = SimpleNamespace(returncode=7, poll=lambda: 7)
    with pytest.raises(RuntimeError, match="second exited early.*7"):
        wait_workers_ready(
            [
                ("http://test/first/health", healthy, "first"),
                ("http://test/second/health", exited, "second"),
            ],
            600,
            prefix="test",
        )


@pytest.fixture
def child_processes(monkeypatch):
    children = []

    class Child:
        fail_at = None
        exit_at = None

        def __init__(self, command, **kwargs):
            index = len(children)
            if index == self.fail_at:
                raise OSError("spawn failed")
            self.stdout = io.StringIO("")
            self.returncode = 7 if index == self.exit_at else None
            self.env = kwargs.get("env")
            self.start_new_session = kwargs.get("start_new_session", False)
            self.terminations = 0
            children.append(self)

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminations += 1
            self.returncode = -15

        def kill(self):
            self.returncode = -9

    monkeypatch.setattr(subprocess, "Popen", Child)
    try:
        yield children
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()


def test_mock_manager_starts_the_whole_batch_before_health(
    child_processes, monkeypatch
):
    def health(url, **kwargs):
        assert len(child_processes) == 3, "mock workers were started serially"
        return True

    monkeypatch.setattr(process_helpers, "_http_ok", health)
    manager = MockWorkerManager()
    try:
        processes, urls, ids = manager.start_workers(n=3)
        assert len(processes) == len(urls) == len(ids) == 3
        assert len(set(urls)) == 3
        assert all(process.poll() is None for process in processes)
    finally:
        manager.stop_all()
    assert all(child.poll() is not None for child in child_processes)


def test_single_worker_launch_still_waits_for_health(child_processes, monkeypatch):
    checked = []

    def health(url, **kwargs):
        assert len(child_processes) == 1
        checked.append(url)
        return True

    monkeypatch.setattr(process_helpers, "_http_ok", health)
    running = launch_worker([sys.executable, "worker"], ready_url="http://test/health")
    try:
        assert checked == ["http://test/health"]
        assert running.alive()
    finally:
        running.stop()


@pytest.mark.parametrize("new_session", [False, True])
def test_logged_process_inherits_environment_and_applies_overrides(
    child_processes, tmp_path, monkeypatch, new_session
):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "model-cache"))
    monkeypatch.setenv("PROCESS_ENV_TEST", "parent")
    running = launch_process(
        [sys.executable, "replay"],
        label="replay",
        log_path=tmp_path / "replay.log",
        env={"PROCESS_ENV_TEST": "case"},
        start_new_session=new_session,
    )
    try:
        assert running.proc.env["HF_HOME"] == str(tmp_path / "model-cache")
        assert running.proc.env["PROCESS_ENV_TEST"] == "case"
        assert running.proc.start_new_session is new_session
        assert (tmp_path / "replay.log").is_file()
        assert running.alive()
    finally:
        running.stop()


def test_logged_process_stops_the_child_when_log_creation_fails(
    child_processes, tmp_path
):
    with pytest.raises(OSError):
        launch_process([sys.executable, "replay"], label="replay", log_path=tmp_path)
    assert len(child_processes) == 1
    assert child_processes[0].poll() is not None


def test_failed_mock_batch_stops_new_children_and_preserves_existing_workers(
    child_processes, monkeypatch
):
    def health(url, **kwargs):
        return True

    monkeypatch.setattr(process_helpers, "_http_ok", health)
    manager = MockWorkerManager()
    try:
        existing, _, _ = manager.start_worker()
        subprocess.Popen.fail_at = 2
        with pytest.raises(OSError, match="spawn failed"):
            manager.start_workers(n=2)
        assert existing.poll() is None
        assert child_processes[1].poll() is not None
    finally:
        manager.stop_all()
    assert existing.terminations == child_processes[1].terminations == 1
