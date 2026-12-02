"""Pause one Router thread at a timing boundary while its peers keep running."""

from __future__ import annotations

import json
import queue
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path


class RequestPause:
    """Use GDB non-stop mode to inject events at a chosen scheduling boundary."""

    def __init__(self, process_id: int, log_path: Path):
        executable = shutil.which("gdb")
        if executable is None:
            raise AssertionError("Router timing scenarios require gdb on PATH")
        self.log = log_path.open("w", encoding="utf-8")
        self.replies = queue.Queue()
        self.stops = queue.Queue()
        self.token = 0
        self.breakpoint = None
        self.process = subprocess.Popen(
            [executable, "--quiet", "--nx", "--interpreter=mi2"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        try:
            self.command("-gdb-set pagination off")
            self.command("-gdb-set debuginfod enabled off")
            self.command("-gdb-set non-stop on")
            self.command("-gdb-set mi-async on")
            self.command(f"-target-attach {process_id}")
            self.command("-exec-continue --all")
            self._resume_other_threads()
        except BaseException:
            self.close()
            raise

    def _read(self):
        for line in self.process.stdout:
            self.log.write(line)
            self.log.flush()
            if re.match(r"\d+\^", line):
                self.replies.put(line)
            if line.startswith('*stopped,reason="breakpoint-hit"'):
                self.stops.put(line)

    def command(self, command, *, allow_error=False):
        self.token += 1
        self.process.stdin.write(f"{self.token}{command}\n")
        self.process.stdin.flush()
        try:
            reply = self.replies.get(timeout=60)
        except queue.Empty as error:
            raise AssertionError(f"Debugger command timed out: {command}") from error
        assert reply.startswith(f"{self.token}^"), reply
        if not allow_error:
            assert not reply.startswith(f"{self.token}^error"), reply
        return reply

    def arm(self, function, *, ignore=0):
        reply = self.command(f"-break-insert {json.dumps(function)}", allow_error=True)
        if "^error" in reply:
            assert "not defined" in reply, reply
            # Some Rust/GDB versions expose only fully instantiated generic
            # names. Use their debug-info definition location, which places
            # one breakpoint across every instance at the same function entry.
            expression = "^" + re.escape(function) + "[<]"
            symbols = self.command(
                f"-symbol-info-functions --name {json.dumps(expression)}"
            )
            files = set(re.findall(r'\bfilename="([^"]+)"', symbols))
            lines = set(re.findall(r'\bline="(\d+)"', symbols))
            assert len(files) == len(lines) == 1, (
                f"Router must retain an unambiguous definition for {function}: {symbols}"
            )
            location = f"{files.pop()}:{lines.pop()}"
            reply = self.command(f"-break-insert {json.dumps(location)}")
        match = re.search(r'number="(\d+)"', reply)
        assert match is not None and 'addr="<PENDING>"' not in reply, (
            f"Router must retain the {function} function symbol: {reply}"
        )
        self.breakpoint = match.group(1)
        if ignore:
            self.command(f"-break-after {self.breakpoint} {ignore}")

    def _resume_other_threads(self, stopped=None):
        # Non-stop attach notifications arrive asynchronously. Five immediate
        # continues can finish before the remaining SIGSTOP notifications arrive.
        deadline = time.monotonic() + 5
        quiet = 0
        while time.monotonic() < deadline:
            threads = re.split(r'\{id="(\d+)"', self.command("-thread-info"))
            resumed = False
            for index in range(1, len(threads), 2):
                thread_id, details = threads[index : index + 2]
                if thread_id != stopped and 'state="stopped"' in details:
                    self.command(f"-exec-continue --thread {thread_id}")
                    resumed = True
            quiet = 0 if resumed else quiet + 1
            if quiet >= 2:
                return
            time.sleep(0.05)
        raise AssertionError("Router peer threads stayed stopped after debugger attach")

    def wait(self):
        try:
            stop = self.stops.get(timeout=15)
        except queue.Empty as error:
            raise AssertionError(
                "Router did not reach the armed timing boundary"
            ) from error
        breakpoint = re.search(r'\bbkptno="(\d+)(?:\.\d+)?"', stop)
        assert breakpoint is not None and breakpoint.group(1) == self.breakpoint, stop
        stopped = re.search(r'thread-id="(\d+)"', stop).group(1)
        # Attach notifications can stop another thread after the initial continue.
        # Keep only the request at its breakpoint while event subscribers run.
        self._resume_other_threads(stopped)

    def resume(self, *, keep_breakpoint=False):
        if self.breakpoint is not None and not keep_breakpoint:
            self.command(f"-break-delete {self.breakpoint}")
            self.breakpoint = None
        self.command("-exec-continue --all")

    def close(self):
        if self.process.poll() is None:
            try:
                self.command("-target-detach")
                self.command("-gdb-exit")
                self.process.wait(timeout=5)
            finally:
                if self.process.poll() is None:
                    self.process.kill()
                    self.process.wait(timeout=5)
        self.reader.join(timeout=5)
        self.log.close()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()
