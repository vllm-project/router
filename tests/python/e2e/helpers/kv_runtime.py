"""Mock workers and per-scenario observations of the real Router."""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import random
import re
import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import requests
from prometheus_client.parser import text_string_to_metric_families

from tests.python.e2e.function.helpers.launch import (
    find_distinct_available_ports,
    router_launch_prefix,
)
from tests.python.e2e.helpers.kv_events import KvEventProxy, batch_events
from tests.python.helpers.mock_worker import kv_store
from tests.python.helpers.process import launch_router, router_cmd


BLOCK_SIZE = 16
MOCK_CACHE_BLOCKS = 1024
PROMPT_TOKENS = 33
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")
_WAIT_DEADLINE = ContextVar("acc_wait_deadline", default=None)


def wait_for(predicate, description, timeout=15):
    """Return the first truthy observation within the enclosing wait's deadline."""
    deadline = time.monotonic() + timeout
    enclosing = _WAIT_DEADLINE.get()
    if enclosing is not None:
        deadline = min(deadline, enclosing)
    token = _WAIT_DEADLINE.set(deadline)
    try:
        while time.monotonic() < deadline:
            value = predicate()
            if value and time.monotonic() < deadline:
                return value
            time.sleep(min(0.01, max(0, deadline - time.monotonic())))
        raise AssertionError(f"Timed out waiting for {description}")
    finally:
        _WAIT_DEADLINE.reset(token)


class Worker:
    """A bounded mock prefix cache that emits the normal KV event payloads."""

    def __init__(self, events, *, reported_hash="sha256_cbor"):
        self.events = events
        self.reported_hash = reported_hash
        self.valid_event_hash = True
        self.rank = 0
        self.transform_events = None
        self.capabilities = None
        self.cache: dict[bytes, None] = {}
        self.lock = threading.Lock()
        self.start()

    def start(self):
        with self.lock:
            self.instance_id = uuid4().hex
            self.cache.clear()
            self.online = True

    def stop(self):
        with self.lock:
            self.online = False

    def clear(self):
        with self.lock:
            self.cache.clear()
            return self.events.publish_worker_events(
                [{"type": "AllBlocksCleared"}], rank=self.rank
            )

    def prime(self, tokens):
        with self.lock:
            cached_tokens = 0
            prefix_length = (len(tokens) - 1) // BLOCK_SIZE * BLOCK_SIZE
            if prefix_length > 0:
                event = kv_store(tokens[:prefix_length], BLOCK_SIZE)
                hashes = event["block_hashes"]
                for digest in hashes:
                    if digest not in self.cache:
                        break
                    cached_tokens += BLOCK_SIZE
                events = []
                if cached_tokens < prefix_length:
                    if not self.valid_event_hash:
                        event["block_hashes"] = [bytes(32) for _ in hashes]
                    events.append(event)
                for digest in hashes:
                    self.cache.pop(digest, None)
                    self.cache[digest] = None
                evicted = []
                while len(self.cache) > MOCK_CACHE_BLOCKS:
                    digest = next(iter(self.cache))
                    del self.cache[digest]
                    evicted.append(digest)
                if evicted:
                    events.append(
                        dict(
                            type="BlockRemoved",
                            block_hashes=evicted,
                            medium="GPU",
                            group_idx=0,
                        )
                    )
                if events:
                    if self.transform_events is not None:
                        events = self.transform_events(events)
                    self.events.publish_worker_events(events, rank=self.rank)
            return cached_tokens


@dataclass
class ResponseGate:
    entered: threading.Event = field(default_factory=threading.Event)
    release: threading.Event = field(default_factory=threading.Event)


class WorkerGateway:
    """Expose a mock worker over HTTP and record the Router's selected backend."""

    def __init__(self, worker: Worker):
        self.worker = worker
        self.rank_workers = {0: worker}
        self.received_ranks = {}
        self.native_only = False
        self.native_info_requests = 0
        self.replay_enabled = True
        self.render_status = 404
        self.render_requests = 0
        self.transform_response = None
        self.gates: dict[str, ResponseGate] = {}
        self.received: dict[str, int] = {}
        self.metrics_gate: ResponseGate | None = None
        self.metrics_status = 200
        self.metrics_requests = 0
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def send_body(self, body, content_type, status=200):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def send_json(self, body, status=200):
                self.send_body(json.dumps(body).encode(), "application/json", status)

            def do_GET(self):
                try:
                    if not worker.online:
                        self.send_json({"error": "worker stopped"}, 503)
                    elif self.path in ("/health", "/health_generate"):
                        self.send_json({"status": "ok"})
                    elif self.path == "/get_server_info":
                        if gateway.native_only:
                            self.send_json({}, 404)
                            return
                        self.send_json(
                            {
                                "model_id": "acc-model",
                                "kv_block_size": BLOCK_SIZE,
                                "instance_id": worker.instance_id,
                                "dp_size": len(gateway.rank_workers),
                            }
                        )
                    elif self.path == "/kv_event_sources":
                        sources = {}
                        for rank, member in gateway.rank_workers.items():
                            sources.update(
                                member.events.source(
                                    rank=rank, replay=gateway.replay_enabled
                                )
                            )
                        self.send_json(sources)
                    elif self.path == "/kv_routing_capabilities":
                        self.send_json(
                            worker.capabilities or {},
                            200 if worker.capabilities else 404,
                        )
                    elif self.path.startswith("/server_info"):
                        gateway.native_info_requests += 1
                        self.send_json(
                            {
                                "vllm_config": {
                                    "instance_id": worker.instance_id,
                                    "parallel_config": {
                                        "data_parallel_size": len(gateway.rank_workers)
                                    },
                                    "model_config": {"model": "acc-model"},
                                    "cache_config": {
                                        "block_size": BLOCK_SIZE,
                                        "prefix_caching_hash_algo": worker.reported_hash,
                                    },
                                }
                            }
                        )
                    elif self.path == "/v1/models":
                        self.send_json(
                            {
                                "data": [
                                    {"id": name, "object": "model"}
                                    for name in ("acc-model", "acc-alias")
                                ]
                            }
                        )
                    elif self.path == "/metrics":
                        gateway.metrics_requests += 1
                        gate = gateway.metrics_gate
                        if gate:
                            gate.entered.set()
                            if not gate.release.wait(10):
                                raise TimeoutError("Metrics gate was not released")
                        samples = []
                        for rank, member in gateway.rank_workers.items():
                            labels = f'engine="{rank}",block_size="{BLOCK_SIZE}",enable_prefix_caching="True"'
                            if member.reported_hash is not None:
                                labels += f',prefix_caching_hash_algo="{member.reported_hash}"'
                            samples.append(f"vllm:cache_config_info{{{labels}}} 1\n")
                        self.send_body(
                            "".join(samples).encode(),
                            "text/plain",
                            gateway.metrics_status,
                        )
                    else:
                        self.send_json({}, 404)
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as error:
                    self.server.errors.append(repr(error))
                    self.close_connection = True

            def do_POST(self):
                try:
                    if self.path in (
                        "/render",
                        "/tokenize",
                        "/v1/completions/render",
                        "/v1/chat/completions/render",
                    ):
                        gateway.render_requests += 1
                        self.send_json(
                            {"error": "token preparation unavailable"},
                            gateway.render_status,
                        )
                        return
                    if self.path != "/v1/completions":
                        self.send_json({}, 404)
                        return
                    if not worker.online:
                        self.send_json({"error": "worker stopped"}, 503)
                        return
                    length = int(self.headers["Content-Length"])
                    request = json.loads(self.rfile.read(length))
                    tokens = request["prompt"]
                    if isinstance(tokens, str):
                        tokens = [100 + ord(character) for character in tokens]
                    prompts = tokens if isinstance(tokens[0], list) else [tokens]
                    rank = int(self.headers.get("X-data-parallel-rank", "0"))
                    selected_worker = gateway.rank_workers[rank]
                    input_tokens = sum(len(prompt) for prompt in prompts)
                    cached = sum(selected_worker.prime(prompt) for prompt in prompts)
                    tag = request.get("user", "")
                    gateway.received[tag] = gateway.received.get(tag, 0) + 1
                    gateway.received_ranks[tag] = rank
                    gate = gateway.gates.get(tag)
                    if gate is not None:
                        gate.entered.set()
                        if not gate.release.wait(60):
                            raise TimeoutError("Completion gate was not released")
                    usage = {
                        "prompt_tokens": input_tokens,
                        "completion_tokens": 1,
                        "total_tokens": input_tokens + 1,
                        "prompt_tokens_details": {"cached_tokens": cached},
                    }
                    response = {
                        "id": f"cmpl-{tag}",
                        "object": "text_completion",
                        "created": 0,
                        "model": request["model"],
                        "choices": [
                            {"index": 0, "text": "ok", "finish_reason": "length"}
                        ],
                        "usage": usage,
                    }
                    if gateway.transform_response is not None:
                        gateway.transform_response(response)
                    if request.get("stream"):
                        self.send_body(
                            f"data: {json.dumps(response)}\n\ndata: [DONE]\n\n".encode(),
                            "text/event-stream",
                        )
                    else:
                        self.send_json(response)
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as error:
                    self.server.errors.append(repr(error))
                    self.close_connection = True

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.server.errors = []
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        for gate in self.gates.values():
            gate.release.set()
        if self.metrics_gate:
            self.metrics_gate.release.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        assert not self.thread.is_alive(), "Worker HTTP server did not stop"
        assert not self.server.errors, self.server.errors


class Scenario:
    def __init__(self, directory: Path, *, strict=False):
        self.workers = []
        self.directory = directory
        self.strict = strict
        self.proxies = []
        self.gateways = []
        self.router = None
        self.observations = []
        self.random = random.Random(0)
        self.a_prompts = []
        self.b_prompts = []
        self.b_lock = threading.Lock()
        self.b_stop = threading.Event()
        self.b_thread = None
        self.b_errors = []

    def start_workers(self, *, a_hash="sha256_cbor", count=2):
        for index in range(count):
            proxy = KvEventProxy()
            self.proxies.append(proxy)
            worker = Worker(
                proxy, reported_hash=a_hash if index == 0 else "sha256_cbor"
            )
            self.workers.append(worker)
            self.gateways.append(WorkerGateway(worker))
            worker.clear()

    def start(self):
        try:
            self.start_workers()
            self.start_router()
            for index, prompts in enumerate((self.a_prompts, self.b_prompts)):
                for _ in range(12):
                    tokens = self.new_prompt()
                    self.prime(index, tokens)
                    prompts.append(tokens)
            self.check_b()
            self.assert_a_credit(True)
            self.start_b_monitor()
            return self
        except BaseException:
            self.close()
            raise

    @property
    def a(self):
        return self.proxies[0]

    def new_prompt(self, length=PROMPT_TOKENS):
        return [self.random.randrange(100, 20000) for _ in range(length)]

    def lines(self):
        with self.router.lock:
            return [ANSI_ESCAPE.sub("", line) for line in self.router.lines]

    def wait_sequence(self, index, sequence, *, after=0, timeout=15, channel=None):
        source = (
            self.gateways[index].url
            if self.pd or self.gateways[index].native_only
            else self.workers[index].instance_id
        )

        def applied():
            for line in self.lines()[after:]:
                if "sequence advanced" not in line or f"source={source}" not in line:
                    continue
                if (
                    channel is not None
                    and f"kv_index {channel} sequence advanced" not in line
                ):
                    continue
                match = re.search(r"\bseq=(\d+)", line)
                if match and int(match.group(1)) >= sequence:
                    return True
            return False

        return wait_for(applied, f"rank {index} applied sequence {sequence}", timeout)

    def start_router(
        self,
        *,
        worker_indices=(0, 1),
        cache_workers=None,
        pd=False,
        policy="kv_aware",
        extra_args=(),
        static_events=True,
        extra_env=None,
    ):
        self.pd = pd
        port, metrics_port = find_distinct_available_ports(2)
        self.url = f"http://127.0.0.1:{port}"
        self.metrics_url = f"http://127.0.0.1:{metrics_port}/metrics"
        prefix = router_launch_prefix()
        command = router_cmd(
            prefix[0],
            host="127.0.0.1",
            port=port,
            worker_urls=[self.gateways[index].url for index in worker_indices],
            worker_startup_timeout_secs=120,
            prometheus_host="127.0.0.1",
            prometheus_port=metrics_port,
            policy=policy,
            router_temperature=0,
            kv_event_strict_recovery=self.strict,
            disable_retries=True,
            log_level="debug",
        )
        command[1:1] = prefix[1:]
        command.extend(extra_args)
        if pd:
            start = command.index("--worker-urls")
            del command[start : start + 1 + len(worker_indices)]
            command.append("--vllm-pd-disaggregation")
            if static_events:
                command.extend(["--kv-event-model", "acc-model"])
            for index in worker_indices:
                gateway = self.gateways[index]
                proxy = self.proxies[index]
                role = "--prefill" if index < 2 else "--decode"
                command.extend([role, gateway.url])
                if not static_events:
                    continue
                command.extend(["--pd-kv-events", f"{gateway.url}={proxy.endpoint}"])
                command.extend(
                    [
                        "--kv-event-replay-source",
                        f"{gateway.url}={proxy.replay_endpoint}",
                    ]
                )
                command.extend(
                    ["--kv-event-topic", f"{gateway.url}={proxy.topic.decode()}"]
                )
        self.router = launch_router(
            command,
            router_url=self.url,
            keep_log=True,
            log_path=self.directory / f"router-{uuid4().hex[:8]}.log",
            log_prefix="acc",
            timeout=180,
            env={
                "RUST_LOG": "info,vllm_router_rs::kv_index=debug,vllm_router_rs::policies::kv_aware=debug,vllm_router_rs::routers::http::router=debug",
                "NO_PROXY": "127.0.0.1,localhost",
                "RUST_LOG_STYLE": "never",
                "TOKIO_WORKER_THREADS": "8",
                **(extra_env or {}),
            },
        )
        for index in worker_indices if cache_workers is None else cache_workers:
            assert self.proxies[index].subscribed.wait(15), (
                f"Router did not subscribe to worker {index}"
            )

    def register_worker(self, index, *, add=True):
        operation = "add_worker" if add else "remove_worker"
        with requests.Session() as session:
            session.trust_env = False
            response = session.post(
                f"{self.url}/{operation}",
                params={"url": self.gateways[index].url},
                timeout=15,
            )
        assert response.ok, response.text

    def clear_worker(self, index):
        return self.workers[index].clear()

    def prime(self, index, tokens, *, applied=True):
        before = self.proxies[index].last_sequence()
        self.workers[index].prime(tokens)
        stored = wait_for(
            lambda: next(
                (
                    seq
                    for seq, body in self.proxies[index].events_after(before).items()
                    if any(
                        event["type"] == "BlockStored" for event in batch_events(body)
                    )
                ),
                None,
            ),
            f"Store from worker {index}",
        )
        if self.router is not None and applied:
            self.wait_sequence(index, stored)
        return stored

    def completion(
        self, tokens, *, tag=None, stream=False, model="acc-model", extra=None
    ):
        tag = tag or uuid4().hex
        started = time.perf_counter()
        usage = {}
        first_token = None
        with requests.Session() as session:
            session.trust_env = False
            with session.post(
                f"{self.url}/v1/completions",
                json={
                    "model": model,
                    "prompt": tokens,
                    "max_tokens": 1,
                    "min_tokens": 1,
                    "temperature": 0,
                    "user": tag,
                    "stream": stream,
                    **({"stream_options": {"include_usage": True}} if stream else {}),
                    **(extra or {}),
                },
                stream=stream,
                timeout=120,
            ) as response:
                response.raise_for_status()
                if stream:
                    done = False
                    for line in response.iter_lines(chunk_size=1):
                        if not line.startswith(b"data: "):
                            continue
                        payload = line[6:]
                        if payload == b"[DONE]":
                            done = True
                            break
                        chunk = json.loads(payload)
                        assert not chunk.get("error"), chunk
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                        if (
                            any(
                                choice.get("text")
                                for choice in chunk.get("choices", [])
                            )
                            and first_token is None
                        ):
                            first_token = time.perf_counter() - started
                    assert done, "Incomplete SSE response"
                    assert first_token is not None, (
                        "SSE response contained no output token"
                    )
                else:
                    result = response.json()
                    assert result.get("choices"), result
                    usage = result.get("usage", {})
        selected = [
            i for i, gateway in enumerate(self.gateways) if tag in gateway.received
        ]
        assert len(selected) == (2 if self.pd else 1), (
            f"Request {tag} visited workers {selected}"
        )
        result = {
            "tag": tag,
            "worker": selected[0],
            "rank": self.gateways[selected[0]].received_ranks[tag],
            "input_tokens": usage["prompt_tokens"],
            "usage": usage,
            "elapsed_seconds": time.perf_counter() - started,
            "ttft_seconds": first_token,
        }
        self.observations.append(result)
        if self.pd:
            result["decode_worker"] = selected[1]
        return result

    def decision(self, worker_index, *, after, input_tokens=None, rank=None):
        worker = self.gateways[worker_index].url
        if rank is not None:
            worker = f"{worker}@{rank}"

        def find():
            for line in reversed(self.lines()[after:]):
                if "KV prefix decision" not in line or f'worker="{worker}"' not in line:
                    continue
                if input_tokens is not None:
                    inputs = re.search(r"\binput_tokens=(\d+)", line)
                    if inputs is None or int(inputs.group(1)) != input_tokens:
                        continue
                match = re.search(r"new_prefill_tokens=(\d+)", line)
                if match:
                    return int(match.group(1)) + 1
            return None

        # Offset by one so a legitimate zero would not be treated as a missing observation.
        return wait_for(find, f"KV decision for worker {worker_index}") - 1

    @contextlib.contextmanager
    def hold_b_receipt(self):
        tag = uuid4().hex
        gate = ResponseGate()
        self.gateways[1].gates[tag] = gate
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(self.completion, self.b_prompts[0], tag=tag)
            try:
                assert gate.entered.wait(15), "B's warmed request was not selected"
                yield
            finally:
                gate.release.set()
                result = future.result(timeout=30)
                assert result["worker"] == 1
                self.gateways[1].gates.pop(tag, None)

    def assert_a_credit(
        self, trusted, *, tokens=None, actual_cached=None, model="acc-model"
    ):
        tokens = tokens or self.a_prompts.pop()
        with self.hold_b_receipt():
            before_log = len(self.lines())
            result = self.completion(tokens, model=model)
            assert result["worker"] == 0, (
                "The held B receipt must make the A probe deterministic"
            )
            expected = 1 if trusted else len(tokens)
            result["new_prefill_tokens"] = self.decision(0, after=before_log)
            assert result["new_prefill_tokens"] == expected, result
            if actual_cached is not None:
                details = result["usage"].get("prompt_tokens_details") or {}
                hits = details.get("cached_tokens")
                result["worker_cached_tokens"] = hits
                assert hits == actual_cached, result
        return result

    def check_b(self, *, updates=False, prompt_tokens=PROMPT_TOKENS):
        with self.b_lock:
            assert not self.b_errors, self.b_errors
            if updates:
                clear = self.clear_worker(1)
                self.wait_sequence(1, clear)
                self.b_prompts = [self.new_prompt(prompt_tokens) for _ in range(2)]
                for tokens in self.b_prompts:
                    self.prime(1, tokens)
            before_log = len(self.lines())
            result = self.completion(self.b_prompts[0], stream=True)
            assert result["worker"] == 1, result
            assert (
                self.decision(1, after=before_log, input_tokens=result["input_tokens"])
                == 1
            )
            return result

    def monitor_b(self):
        while not self.b_stop.wait(0.25):
            try:
                result = self.check_b()
                result["background_b"] = True
                cached = (result["usage"].get("prompt_tokens_details") or {}).get(
                    "cached_tokens"
                )
                assert cached == result["input_tokens"] - 1, result
            except Exception as error:
                self.b_errors.append(repr(error))
                return

    def start_b_monitor(self):
        self.b_thread = threading.Thread(target=self.monitor_b, daemon=True)
        self.b_thread.start()

    def stop_b_monitor(self):
        self.b_stop.set()
        if self.b_thread is not None:
            self.b_thread.join(timeout=10)
            assert not self.b_thread.is_alive(), "Background B probe did not stop"
        assert not self.b_errors, self.b_errors

    def gap(self, *, count=2, index=0):
        before = self.recovery_count("sequence_gap")
        self.pause_source(index, keep_live=True)
        proxy = self.proxies[index]
        missing, trigger, after = proxy.inject_gap(count=count)
        request = proxy.request(missing[0], after=after)
        self.wait_recovery("sequence_gap", before)
        return missing, trigger, request

    def pause_a(self):
        self.pause_source(0)

    def pause_source(self, index, *, keep_live=False):
        proxy = self.proxies[index]
        proxy.pause_at_idle()
        if keep_live:
            proxy.keep_live_until_gap()
        # This live barrier proves the just-completed idle replay handed back
        # to live ingestion. The following gap then enters the live-gap path.
        barrier = proxy.append_empty()[0]
        self.wait_sequence(index, barrier, channel="live")

    def metric(self, name, **labels):
        deadline = _WAIT_DEADLINE.get()
        if deadline is None:
            deadline = time.monotonic() + 10
        last_error = None
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                with requests.Session() as session:
                    session.trust_env = False
                    response = session.get(self.metrics_url, timeout=min(10, remaining))
                response.raise_for_status()
            except (
                requests.ConnectionError,
                requests.Timeout,
                requests.exceptions.ChunkedEncodingError,
            ) as error:
                last_error = error
            except requests.HTTPError as error:
                if not 500 <= error.response.status_code < 600:
                    raise
                last_error = error
            else:
                # Socket timeouts do not bound the complete scrape's duration.
                if time.monotonic() >= deadline:
                    break
                value = sum(
                    sample.value
                    for family in text_string_to_metric_families(response.text)
                    for sample in family.samples
                    if sample.name == name
                    and all(
                        sample.labels.get(key) == value for key, value in labels.items()
                    )
                )
                # Include lazy parsing and aggregation in the same budget.
                if time.monotonic() < deadline:
                    return value
                break
            time.sleep(min(0.05, max(0, deadline - time.monotonic())))
        raise AssertionError(
            f"Timed out querying Router metric {name} {labels}"
        ) from last_error

    def recovery_count(self, reason):
        return self.metric(
            "vllm_router_kv_source_recovery_events_total",
            mode="strict" if self.strict else "compatible",
            reason=reason,
        )

    def wait_recovery(self, reason, before):
        last = None

        def advanced():
            nonlocal last
            last = self.recovery_count(reason)
            return last > before

        try:
            wait_for(advanced, f"recovery reason {reason}")
        except AssertionError as error:
            raise AssertionError(
                f"Recovery {reason}: before={before}, last={last}"
            ) from error

    def replay_count(self, outcome):
        return self.metric("vllm_router_kv_replay_outcomes_total", outcome=outcome)

    def rss_bytes(self) -> int | None:
        try:
            status = Path(f"/proc/{self.router.proc.pid}/status").read_text()
        except (FileNotFoundError, PermissionError):
            return None
        match = re.search(r"^VmRSS:\s+(\d+)", status, re.MULTILINE)
        return int(match.group(1)) * 1024 if match else None

    def recover(self):
        applied = self.replay_count("applied")
        after = len(self.lines())
        target = self.a.last_sequence()
        self.a.resume()
        self.wait_sequence(0, target, after=after)
        # A caller may already have resumed the stream and only be draining
        # bootstrap replay. Assert transition reasons in the specific scenarios
        # that actually change trust; every successful replay counts an outcome.
        wait_for(
            lambda: self.replay_count("applied") > applied, "applied replay outcome"
        )
        self.check_b(updates=True)

    def close(self):
        self.b_stop.set()
        if self.b_thread is not None:
            self.b_thread.join(timeout=10)
        try:
            with contextlib.ExitStack() as cleanup:
                for proxy in self.proxies:
                    cleanup.callback(proxy.close)
                for gateway in self.gateways:
                    cleanup.callback(gateway.close)
                if self.router is not None:
                    cleanup.callback(self.router.stop)
        finally:
            self.directory.mkdir(parents=True, exist_ok=True)
            (self.directory / "observations.json").write_text(
                json.dumps(self.observations, indent=2), encoding="utf-8"
            )
        if self.b_thread is not None:
            assert not self.b_thread.is_alive(), "Background B probe did not stop"
        assert not self.b_errors, self.b_errors
