"""Shared leases and listener ownership for delayed-binding test workers."""

from __future__ import annotations

import errno
import os
import random
import socket
import subprocess
import sys
import tempfile
from collections.abc import Collection
from contextlib import ExitStack, contextmanager
from pathlib import Path


def find_free_port() -> int:
    """Return an available TCP port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def find_available_port() -> int:
    return find_distinct_available_ports(1)[0]


def find_distinct_available_ports(count: int) -> list[int]:
    """Find free ports; delayed binders must keep ``reserve_available_ports`` open."""
    with reserve_available_ports(count) as ports:
        return ports


def _port_candidates() -> list[int]:
    # Engine listeners and outgoing connections use bind(0) during model loading.
    # Keep delayed ZMQ listeners out of that automatically allocated range.
    low, high = 32768, 65535
    if sys.platform == "linux":
        try:
            values = Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()
            start, end = map(int, values)
            if 0 < start <= end <= 65535:
                low, high = start, end
        except (OSError, ValueError):
            pass
    ports = [port for port in range(10000, 65536) if not low <= port <= high]
    random.SystemRandom().shuffle(ports)
    return ports


def _port_lease_permission_error(error: PermissionError, path: Path) -> PermissionError:
    return PermissionError(
        error.errno,
        "Cannot access the E2E port lease path. Set KV_AWARE_PORT_LEASE_DIR to "
        "a directory where this job can create and open lease files. "
        "Cooperating jobs must use the same directory with writable lease files",
        str(path),
    )


def _port_lease_directory() -> Path:
    configured = os.environ.get("KV_AWARE_PORT_LEASE_DIR", "").strip()
    directory = (
        Path(configured).expanduser()
        if configured
        else Path(tempfile.gettempdir()) / "vllm-router-e2e-ports"
    )
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except PermissionError as error:
        raise _port_lease_permission_error(error, directory) from error
    return directory


def _try_port_lease(directory: Path, port: int):
    """Keep an OS file lock until the test stack stops, including process crashes."""
    path = directory / f"{port}.lock"
    try:
        lease = path.open("a+b")
    except PermissionError as error:
        raise _port_lease_permission_error(error, path) from error
    try:
        if sys.platform == "win32":
            import msvcrt

            if lease.tell() == 0:
                lease.write(b"\0")
                lease.flush()
            lease.seek(0)
            msvcrt.locking(lease.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        lease.close()
        if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            return None
        raise
    return lease


@contextmanager
def reserve_available_ports(count: int, *, exclude: Collection[int] = ()):
    """Lease random free TCP ports across cooperating E2E processes.

    Probe all IPv4 interfaces, matching ZMQ's wildcard bind. File locks let
    workers bind later without another test choosing their unbound ports.
    They do not occupy TCP sockets, and the OS releases them on process exit.
    ``KV_AWARE_PORT_LEASE_DIR`` selects a writable shared lease directory.
    """
    if count < 1:
        raise ValueError("count must be >= 1")
    directory = _port_lease_directory()
    ports: list[int] = []
    with ExitStack() as leases:
        for port in _port_candidates():
            if port in exclude:
                continue
            lease = _try_port_lease(directory, port)
            if lease is None:
                continue
            leases.enter_context(lease)
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                    if sys.platform == "win32":
                        probe.setsockopt(
                            socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1
                        )
                    probe.bind(("0.0.0.0", port))
            except OSError as error:
                lease.close()
                if error.errno in (errno.EADDRINUSE, errno.EACCES):
                    continue
                raise
            ports.append(port)
            if len(ports) == count:
                break
        if len(ports) != count:
            raise RuntimeError(f"Could not reserve {count} free E2E TCP ports")
        yield ports


def owns_listener(proc: subprocess.Popen, host: str, port: int) -> bool:
    """The listener must belong to this launch, including frontend children."""
    import psutil

    addresses = {
        item[4][0] for item in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    }
    try:
        parent = psutil.Process(proc.pid)
        processes = [parent, *parent.children(recursive=True)]
    except psutil.Error:
        return False
    for process in processes:
        try:
            connections = process.net_connections(kind="tcp")
        except psutil.Error:
            continue
        for connection in connections:
            if connection.status != psutil.CONN_LISTEN or not connection.laddr:
                continue
            address, listener_port = connection.laddr
            if listener_port == port and address in addresses | {"0.0.0.0", "::"}:
                return proc.poll() is None
    return False
