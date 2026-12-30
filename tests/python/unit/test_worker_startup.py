"""CPU checks for shared batch readiness and multi-worker startup ownership."""

import io
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from tests.python.helpers import process as process_helpers
from tests.python.helpers.process import (
    launch_process,
    launch_worker,
    wait_workers_ready,
)
from tests.python.helpers.worker_manager import MockWorkerManager

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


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


def test_readiness_rejects_http_200_from_another_process(monkeypatch):
    monkeypatch.setattr(process_helpers, "_http_ok", lambda _: True)
    monkeypatch.setattr(process_helpers, "owns_listener", lambda *args: False)
    process = SimpleNamespace(returncode=None, poll=lambda: None)
    with pytest.raises(TimeoutError):
        wait_workers_ready(
            [("http://127.0.0.1:12345/health", process, "worker")],
            0.01,
            prefix="test",
            interval=0,
            verify_ownership=True,
        )


def test_exit_after_readiness_cannot_be_retried_as_a_startup_collision(monkeypatch):
    first = SimpleNamespace(returncode=None)
    first.poll = lambda: first.returncode
    other = SimpleNamespace(returncode=None, poll=lambda: None)

    def health(url):
        if url.endswith("/other"):
            first.returncode = 1
            return False
        return True

    monkeypatch.setattr(process_helpers, "_http_ok", health)
    with pytest.raises(process_helpers.WorkerStartupError) as failure:
        wait_workers_ready(
            [
                ("http://test/first", first, "first"),
                ("http://test/other", other, "other"),
            ],
            1,
            prefix="test",
            interval=0,
        )
    assert not failure.value.before_ready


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


def test_launch_worker_disables_transparent_huge_pages_by_default(
    child_processes, monkeypatch
):
    monkeypatch.delenv("MIMALLOC_ALLOW_THP", raising=False)
    monkeypatch.setattr(process_helpers, "_http_ok", lambda *args, **kwargs: True)
    running = launch_worker([sys.executable, "worker"], ready_url="http://test/health")
    try:
        assert child_processes[0].env["MIMALLOC_ALLOW_THP"] == "0"
    finally:
        running.stop()


def test_launch_worker_inherits_parent_huge_page_override(
    child_processes, monkeypatch
):
    monkeypatch.setenv("MIMALLOC_ALLOW_THP", "1")
    monkeypatch.setattr(process_helpers, "_http_ok", lambda *args, **kwargs: True)
    running = launch_worker([sys.executable, "worker"], ready_url="http://test/health")
    try:
        assert child_processes[0].env["MIMALLOC_ALLOW_THP"] == "1"
    finally:
        running.stop()


def test_launch_worker_keeps_an_explicit_huge_page_override(
    child_processes, monkeypatch
):
    monkeypatch.setenv("MIMALLOC_ALLOW_THP", "0")
    monkeypatch.setattr(process_helpers, "_http_ok", lambda *args, **kwargs: True)
    running = launch_worker(
        [sys.executable, "worker"],
        ready_url="http://test/health",
        env={"MIMALLOC_ALLOW_THP": "1"},
    )
    try:
        assert child_processes[0].env["MIMALLOC_ALLOW_THP"] == "1"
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
