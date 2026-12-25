"""A real Master, two vLLM engines and a real Router; no mock KV data."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import shutil
import socket
import time
from contextlib import ExitStack
from functools import partial
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import requests
import zmq
from prometheus_client.parser import text_string_to_metric_families

from tests.python.e2e.function.helpers import launch
from tests.python.e2e.helpers.kv_events import batch_events
from tests.python.e2e.helpers.kv_runtime import ANSI_ESCAPE, wait_for
from tests.python.e2e.function.mooncake_store.runtime import (
    _DECISION_LOG,
    _SEQUENCE_LOG,
    _log_fields,
)
from tests.python.helpers.process import launch_process, launch_router, router_cmd

PAIRS = {
    "full-full-same": ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-0.6B"),
    "hybrid-hybrid-same": ("Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-0.8B"),
}
REVISIONS = {
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "Qwen/Qwen3.5-0.8B": "2fc06364715b967f1860aea9cf38778875588b17",
}
wait = partial(wait_for, timeout=45)
EXTERNAL_HITS = "vllm:external_prefix_cache_hits_total"
LOAD_BYTES = "vllm:mooncake_store_operation_bytes_total"
FAILED_KEYS = "vllm:mooncake_store_operation_failed_keys_total"


class NativeFeed:
    """Read the unmodified three-frame wire protocol on the test thread."""

    def __init__(self, context, endpoint, topic=b""):
        self.socket = context.socket(zmq.SUB)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.RCVHWM, 100000)
        self.socket.setsockopt(zmq.SUBSCRIBE, topic)
        self.socket.connect(endpoint)
        self.records = []
        self.keys = set()
        self.last_sequence = None

    def drain(self):
        while self.socket.poll(0):
            frames = self.socket.recv_multipart()
            assert len(frames) == 3, frames
            sequence = int.from_bytes(frames[1], "big")
            if self.last_sequence is not None:
                assert sequence == self.last_sequence + 1, (
                    "Native event stream lost history"
                )
            self.last_sequence = sequence
            for event in batch_events(frames[2]):
                self.records.append((sequence, event))
                kind = event.get("event_type")
                key = event.get("object_key")
                if kind == "stored":
                    assert event["medium"] == "cpu", event
                    self.keys.add(key)
                elif kind == "removed":
                    self.keys.discard(key)
                elif kind == "cleared":
                    self.keys.clear()
        return self.records

    def close(self):
        self.socket.close()


class RealStorePair:
    def __init__(self, directory: Path, group: str, manifest):
        self.directory = directory
        self.group = group
        self.models = PAIRS[group]
        self.manifest = manifest
        # The pinned GDN_ATTN backend rejects batch-invariant mode.
        self.batch_invariant = [
            "0" if "Qwen3.5" in model else "1" for model in self.models
        ]
        self.hybrid = group.startswith("hybrid")
        self.cleanup = ExitStack()
        self.router = None
        self.observations = []
        self.seed_observations = []
        self.baseline_observations = []
        self.session = self.cleanup.enter_context(requests.Session())
        self.session.trust_env = False

    def get(self, url):
        response = self.session.get(url, timeout=15)
        response.raise_for_status()
        return response

    def post(self, url, **kwargs):
        response = self.session.post(url, timeout=180, **kwargs)
        assert response.ok, f"{url}: {response.status_code}: {response.text}"
        return response

    def start(self):
        import torch
        import vllm
        from mooncake.store import MooncakeDistributedStore

        assert vllm.__version__.split("+")[0] == "0.30.0", vllm.__version__
        self.stack = {
            "vllm": vllm.__version__,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "mooncake": version("mooncake-transfer-engine-cuda13"),
        }
        assert self.stack["mooncake"] == "0.3.14", self.stack
        binary = os.environ.get("ROUTER_BIN")
        assert binary, "Set ROUTER_BIN to the native binary under test"
        with Path(binary).open("rb") as stream:
            self.router_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, (
            "This selected test requires two allocated CUDA GPUs; no mock fallback"
        )
        mask = os.environ.get("CUDA_VISIBLE_DEVICES")
        self.gpus = mask.split(",")[:2] if mask else ["0", "1"]
        assert len(self.gpus) == 2 and len(set(self.gpus)) == 2, self.gpus
        self.hardware = [torch.cuda.get_device_name(index) for index in range(2)]
        for model in self.models:
            entry = self.manifest[model]
            path = Path(entry["path"])
            assert path.is_dir() and re.fullmatch(r"[0-9a-f]{40}", entry["revision"]), (
                entry
            )
            assert entry["revision"] == REVISIONS[model], entry
            config = json.loads((path / "config.json").read_text())
            text = config.get("text_config", config)
            kinds = text.get("layer_types", [])
            expected_hybrid = "Qwen3.5" in model
            assert ("linear_attention" in kinds) == expected_hybrid, model

        self.ports = self.cleanup.enter_context(launch.reserve_available_ports(14))
        rpc, metadata, events, metrics = self.ports[:4]
        self.master_address = f"127.0.0.1:{rpc}"
        self.metadata = f"http://127.0.0.1:{metadata}/metadata"
        self.events = f"tcp://127.0.0.1:{events}"
        master = shutil.which("mooncake_master")
        executable = shutil.which("vllm")
        assert master and executable, "Install the pinned real worker/Store image"
        command = [
            master,
            f"--rpc_port={rpc}",
            f"--metrics_port={metrics}",
            "--enable_http_metadata_server=true",
            "--http_metadata_server_host=127.0.0.1",
            f"--http_metadata_server_port={metadata}",
            "--enable_kv_events=true",
            f"--kv_events_bind_endpoint={self.events}",
            f"--kv_events_backend_id={self.master_address}",
            "--kv_events_emit_object_key=true",
            "--logtostderr=true",
        ]
        master_process = launch_process(
            command,
            label="mooncake-master",
            log_path=self.directory / "master.log",
            log_prefix="mooncake",
        )
        self.cleanup.callback(master_process.stop)
        context = zmq.Context()
        self.cleanup.callback(context.term)
        self.master_feed = NativeFeed(context, self.events)
        self.cleanup.callback(self.master_feed.close)

        def master_ready():
            assert master_process.alive(), "Master exited; see master.log"
            try:
                with socket.create_connection(("127.0.0.1", rpc), timeout=0.2):
                    return True
            except OSError:
                return False

        wait(master_ready, "real Master listener")
        # TCP transport requires a LAN address, even for a single-host test.
        address = os.environ.get("MOONCAKE_REAL_LOCAL_IP") or socket.gethostbyname(
            socket.gethostname()
        )
        assert not address.startswith("127."), (
            "Provide an isolated container LAN interface"
        )
        self.store = MooncakeDistributedStore()
        assert (
            self.store.setup(
                address,
                self.metadata,
                16 << 20,
                16 << 20,
                "tcp",
                "",
                self.master_address,
                tenant_id="default",
            )
            == 0
        )
        self.cleanup.callback(self.store.close)
        store_config = {
            "metadata_server": self.metadata,
            "master_server_address": self.master_address,
            "protocol": "tcp",
            "device_name": "",
            "mode": "embedded",
            "global_segment_size": 1 << 30,
            "local_buffer_size": 256 << 20,
            "enable_offload": False,
            "tenant_id": "default",
        }
        store_path = self.directory / "store.json"
        store_path.write_text(json.dumps(store_config))
        self.urls, self.layouts, self.feeds = [], [], []
        pending_workers = []
        for index, model in enumerate(self.models):
            http, live, replay, lookup = self.ports[4 + index * 4 : 8 + index * 4]
            url = f"http://127.0.0.1:{http}"
            topic = uuid4().hex
            feed = NativeFeed(context, f"tcp://127.0.0.1:{live}", topic.encode())
            self.cleanup.callback(feed.close)
            self.feeds.append(feed)
            transfer = {
                "kv_connector": "MooncakeStoreConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {"lookup_rpc_port": lookup},
            }
            args = [
                "--served-model-name",
                self.manifest[model]["path"],
                "--revision",
                self.manifest[model]["revision"],
                "--tokenizer-revision",
                self.manifest[model]["revision"],
                "--worker-extension-cls",
                "tests.python.e2e.function.mooncake_store.real_worker.StoreLayoutProbe",
                "--tensor-parallel-size",
                "1",
                "--max-model-len",
                "4096",
                "--max-num-seqs",
                "1",
                "--max-num-batched-tokens",
                "4096" if "Qwen3.5" in model else "512",
                "--enforce-eager",
                "--kv-cache-memory-bytes",
                str(1 << 30),
                "--enable-prefix-caching",
                "--prefix-caching-hash-algo",
                "sha256_cbor",
                "--enable-prompt-tokens-details",
                "--kv-transfer-config",
                json.dumps(transfer),
                *launch.kv_events_config_argv(
                    zmq_port=live,
                    replay_port=replay,
                    topic=topic,
                ),
            ]
            if "Qwen3.5" in model:
                args += [
                    "--language-model-only",
                    "--mamba-cache-mode",
                    "align",
                    "--prefix-match-unit",
                    "16",
                ]
            worker_log = self.cleanup.enter_context(
                (self.directory / f"worker-{index}.log").open("w", encoding="utf-8")
            )
            proc = launch.popen_launch_vllm_http_worker(
                executable,
                self.manifest[model]["path"],
                url,
                gpu_id=[self.gpus[index]],
                hash_seed="0",
                extra_argv=args,
                log_file=worker_log,
                extra_env={
                    "MOONCAKE_CONFIG_PATH": str(store_path),
                    "VLLM_SERVER_DEV_MODE": "1",
                    "VLLM_BATCH_INVARIANT": self.batch_invariant[index],
                    "VLLM_PLUGINS": "vllm-router-kv-aware",
                    "PYTHONPATH": str(Path(__file__).resolve().parents[5]),
                    "VLLM_HOST_IP": address,
                    "OMP_NUM_THREADS": "2",
                    "HF_HUB_CACHE": str(Path(self.manifest[model]["path"]).parents[2]),
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                },
            )
            self.cleanup.callback(launch.terminate_process, proc)
            pending_workers.append((url, proc, model, time.monotonic() + 900))

        for url, proc, model, deadline in pending_workers:
            launch.wait_worker_health(
                url, timeout=max(1, deadline - time.monotonic()), proc=proc
            )

            def capabilities():
                report = self.get(f"{url}/kv_routing_capabilities").json()
                ranks = report.get("ranks", [])
                return ranks[0] if len(ranks) == 1 else None

            rank = wait(capabilities, f"{model} actual Store capabilities", timeout=120)
            assert rank["model"] == self.manifest[model]["path"], rank
            reports = self.post(
                f"{url}/collective_rpc",
                json={"method": "mooncake_store_layout", "timeout": 30},
            ).json()["results"]
            assert len(reports) == 1, reports
            store_report = reports[0]
            assert store_report["partial_hash_hits"] == rank["partial_hash_hits"]
            access = store_report["access"]
            expected_groups = {
                g["group_idx"] for g in rank["groups"] if g["prefix_cacheable"]
            }
            assert {g["group_idx"] for g in access["groups"]} == expected_groups
            rank["mooncake_store"] = access
            assert (
                access["backend_id"] == self.master_address
                and access["tenant_id"] == "default"
            ), access
            assert any(g["kind"] == "mamba" for g in rank["groups"]) == (
                "Qwen3.5" in model
            ), rank
            self.urls.append(url)
            self.layouts.append(rank)
        prefixes = [self.prefixes(index) for index in range(2)]
        assert prefixes[0] == prefixes[1], prefixes
        self.unit = math.lcm(
            *[
                size
                for rank in self.layouts
                for size in [
                    rank["hash_block_size"],
                    *(g["block_size"] for g in rank["groups"] if g["prefix_cacheable"]),
                    *(g["chunk_tokens"] for g in rank["mooncake_store"]["groups"]),
                ]
            ]
        )
        assert self.unit > 0 and 4 * self.unit + 5 <= 4096, (
            f"Restore probes exceed the configured context: unit={self.unit}: {self.layouts}"
        )
        self.start_router()
        self.write_evidence()

    def prefixes(self, index):
        return {
            prefix
            for g in self.layouts[index]["mooncake_store"]["groups"]
            for prefix in g["object_prefixes"]
        }

    def start_router(self, *, automatic=False):
        if self.router is not None:
            self.router.stop()
        self.router_log = self.directory / f"router-{uuid4().hex[:8]}.log"
        self.url = f"http://127.0.0.1:{self.ports[12]}"
        # 0.30 uses the documented operator binding path. Read declarations
        # from the actual connector, independently of expected hit counts.
        configured = {}
        for url, rank in zip(self.urls, self.layouts, strict=True):
            declared = {
                key: value
                for key, value in rank.items()
                if key not in ("mooncake_store", "publisher_topic", "instance_topic")
            }
            configured[url] = {
                "schema_version": 1,
                "ranks": [declared],
                "mooncake_pools": [
                    {"namespace": None, "access": rank["mooncake_store"]}
                ],
            }
        layout_path = self.directory / "operator-layout.json"
        if not automatic:
            layout_path.write_text(json.dumps(configured, indent=2))
        prefix = launch.router_launch_prefix()
        command = router_cmd(
            prefix[0],
            host="127.0.0.1",
            port=self.ports[12],
            worker_urls=self.urls,
            worker_startup_timeout_secs=120,
            prometheus_host="127.0.0.1",
            prometheus_port=self.ports[13],
            policy="kv_aware",
            router_temperature=0,
            mooncake_store_events=self.events,
            kv_hybrid_layout=None if automatic else str(layout_path),
            disable_retries=True,
            log_level="debug",
        )
        command[1:1] = prefix[1:]
        binding = "automatic" if automatic else "operator"
        self.store_binding = binding
        (self.directory / f"router-{binding}-command.json").write_text(
            json.dumps(command, indent=2)
        )
        self.router = launch_router(
            command,
            router_url=self.url,
            timeout=180,
            log_path=self.router_log,
            log_prefix="mooncake",
            env={"RUST_LOG": "vllm_router_rs=debug", "RUST_LOG_STYLE": "never"},
        )
        self.cleanup.callback(self.router.stop)
        assert "worker-reported KV layout rejected" not in self.router_text(), (
            self.router_text()
        )

    def router_text(self):
        return ANSI_ESCAPE.sub(
            "", self.router_log.read_text(encoding="utf-8", errors="replace")
        )

    def wait_local_clear(self, index, sequence):
        def applied():
            for line in self.router_text().splitlines():
                fields = _log_fields(line, _SEQUENCE_LOG)
                if (
                    fields.get("source") == self.urls[index]
                    and int(fields.get("seq", "-1")) >= sequence
                ):
                    return True
            return False

        wait(applied, f"Router applied worker {index} clear sequence {sequence}")

    def cold(self):
        # A successful GPU-only reset also fences outstanding async offload pins.
        for index, url in enumerate(self.urls):
            feed = self.feeds[index]
            before = len(feed.drain())

            def reset():
                return (
                    self.post(
                        f"{url}/reset_prefix_cache", params={"reset_external": "false"}
                    )
                    .json()
                    .get("success")
                )

            wait(reset, f"worker {index} GPU-only reset")

            def cleared():
                for seq, event in feed.drain()[before:]:
                    if event.get("type") == "AllBlocksCleared":
                        return seq + 1
                return None

            # vLLM publishes queued clear events on its next scheduler step.
            # One token cannot create a hash block or warm the target prefix.
            counters = self.counters(index)
            self.completion(url, index, [42 + index])
            self.wait_accounted(index, counters, 1)
            sequence = wait(cleared, f"worker {index} native cache clear") - 1
            self.wait_local_clear(index, sequence)

    def metric_samples(self, url):
        return [
            sample
            for family in text_string_to_metric_families(
                self.get(f"{url}/metrics").text
            )
            for sample in family.samples
        ]

    def counters(self, index):
        samples = self.metric_samples(self.urls[index])

        def total(name, labels=None):
            return sum(
                sample.value
                for sample in samples
                if sample.name == name
                and all(sample.labels.get(k) == v for k, v in (labels or {}).items())
            )

        assert any(s.name == EXTERNAL_HITS for s in samples), (
            "Missing external cache telemetry"
        )
        return {
            "queries": total("vllm:prefix_cache_queries_total"),
            "external_hits": total(EXTERNAL_HITS),
            "load_bytes": total(LOAD_BYTES, {"operation": "load_get", "status": "ok"}),
            "failed_keys": total(FAILED_KEYS),
            "errors": total("vllm:mooncake_store_operation_total", {"status": "error"}),
        }

    def completion(self, url, index, tokens):
        body = self.post(
            f"{url}/v1/completions",
            json={
                "model": self.manifest[self.models[index]]["path"],
                "prompt": tokens,
                "temperature": 0,
                "max_tokens": 4,
                "min_tokens": 4,
                "ignore_eos": True,
                "seed": 0,
            },
        ).json()
        assert body["usage"]["prompt_tokens"] == len(tokens), body
        assert body["usage"]["completion_tokens"] == 4, body
        assert body["choices"][0]["finish_reason"] in ("stop", "length"), body
        assert "cached_tokens" in body["usage"]["prompt_tokens_details"], body
        return body

    def sync_store(self):
        # A later genuine SDK operation fences native publications from all
        # completed engine saves. This object is outside every KV namespace.
        marker = "router-acceptance-fence-" + uuid4().hex
        assert self.store.put(marker, b"native-publication-fence") == 0

        def stored():
            self.master_feed.drain()
            return marker in self.master_feed.keys

        wait(stored, "later native SDK publication fence")
        assert self.store.remove(marker, force=True) == 0

        def removed():
            self.master_feed.drain()
            return marker not in self.master_feed.keys

        wait(removed, "native SDK fence removal")
        self.master_feed.drain()
        expected = set()
        for rank in self.layouts:
            access = rank["mooncake_store"]
            identity = json.dumps(access, sort_keys=True)
            for g in access["groups"]:
                for key in self.master_feed.keys:
                    if any(key.startswith(prefix) for prefix in g["object_prefixes"]):
                        expected.add((identity, g["group_idx"], key.rsplit("@", 1)[1]))
        for key in self.master_feed.keys:
            assert self.store.batch_is_exist([key]) == [1], key
        self.wait_chunks(len(expected))

    def wait_chunks(self, count):
        def matches():
            samples = self.metric_samples(f"http://127.0.0.1:{self.ports[13]}")
            values = [
                s.value for s in samples if s.name == "vllm_router_mooncake_chunks"
            ]
            return bool(values) and sum(values) == count

        wait(matches, f"Router Store coverage equals {count} real chunks")

    def clean(self):
        self.cold()
        assert self.store.remove_all(force=True) >= 0

        def cleared():
            self.master_feed.drain()
            return not self.master_feed.keys

        wait(cleared, "native Store clear")
        self.wait_chunks(0)
        self.master_feed.drain()
        assert not self.master_feed.keys, self.master_feed.keys

    def prompt(self, length_class):
        length = 3 * self.unit
        if length_class == "incomplete-block":
            length += max(1, self.unit // 2)
        randomizer = random.Random(f"{self.group}:{length_class}")
        return [randomizer.randrange(100, 20000) for _ in range(length)]

    def baseline(self, index, tokens):
        self.clean()

        def gpu_completion(label, prompt, expected_cached):
            before = self.counters(index)
            result = self.completion(self.urls[index], index, prompt)
            self.wait_accounted(index, before, len(prompt))
            after = self.counters(index)
            cached = result["usage"]["prompt_tokens_details"]["cached_tokens"]
            self.baseline_observations.append(
                {
                    "phase": label,
                    "prompt_tokens": len(prompt),
                    "cached_tokens": cached,
                    "expected_cached": expected_cached,
                    "external_hit_delta": after["external_hits"]
                    - before["external_hits"],
                    "load_byte_delta": after["load_bytes"] - before["load_bytes"],
                    "output": result["choices"][0]["text"],
                }
            )
            self.write_evidence()
            assert cached == expected_cached, result
            assert after["external_hits"] == before["external_hits"], (before, after)
            assert after["load_bytes"] == before["load_bytes"], (before, after)
            return result["choices"][0]["text"]

        cold = gpu_completion("cold", tokens, 0)
        restored = cold
        if self.hybrid:
            # GDN has no batch-invariant mode. Match A's 2U -> 3U checkpoint
            # computation using B's local GPU cache, without any Store reads.
            # This is an independent numerical reference for the restored suffix.
            assert 3 * self.unit < len(tokens) < 4 * self.unit
            self.clean()
            gpu_completion("gpu-2U", tokens[: 2 * self.unit + 1], 0)
            gpu_completion("gpu-3U", tokens[: 3 * self.unit + 1], 2 * self.unit)
            restored = gpu_completion("gpu-restored", tokens, 3 * self.unit)
        self.clean()
        return {"cold": cold, "restored": restored}

    def wait_accounted(self, index, before, count):
        wait(
            lambda: self.counters(index)["queries"] - before["queries"] == count,
            f"worker {index} metrics for {count} tokens",
            timeout=30,
        )

    def block_hashes(self, index, tokens):
        from vllm.utils.hashing import sha256_cbor
        from vllm.v1.core.kv_cache_utils import hash_block_tokens

        rank = self.layouts[index]
        size = rank["hash_block_size"]
        parent = bytes.fromhex(rank["root_hash"])
        hashes = {}
        for start in range(0, len(tokens) - size + 1, size):
            parent = hash_block_tokens(
                sha256_cbor, parent, tokens[start : start + size]
            )
            hashes[start + size] = parent.hex()
        return hashes

    def required_keys(self, sender, tokens):
        rank = self.layouts[sender]
        assert len(tokens) % rank["hash_block_size"] == 0
        hashes = self.block_hashes(sender, tokens)
        kinds = {g["group_idx"]: g["kind"] for g in rank["groups"]}
        keys = set()
        for group in rank["mooncake_store"]["groups"]:
            kind = kinds[group["group_idx"]]
            assert kind in ("full_attention", "mamba"), group
            ends = (
                [len(tokens)]
                if kind == "mamba"
                else range(
                    group["chunk_tokens"], len(tokens) + 1, group["chunk_tokens"]
                )
            )
            for end in ends:
                for prefix in group["object_prefixes"]:
                    keys.add(prefix + hashes[end])
        return keys

    def seed(self, sender, tokens):
        # Preserve earlier hybrid checkpoints and also make the full requested
        # boundary available. Full-block probes must still recompute their last
        # token, rather than passing just because later Store objects are absent.
        extended = tokens + [
            1000 + index for index in range(4 * self.unit + 1 - len(tokens))
        ]
        for length in (2 * self.unit, 3 * self.unit, 4 * self.unit):
            prefix = extended[:length]
            required = self.required_keys(sender, prefix)
            phase = {
                "sender": sender,
                "probe_prompt_tokens": len(tokens),
                "prefix_tokens": length,
                "warm_prompt_tokens": length + 1,
                "required_keys": sorted(required),
            }
            self.seed_observations.append(phase)
            self.write_evidence()
            try:
                # The last input token is recomputed. One trailing input token
                # lets the engine export the checkpoint at the target boundary.
                self.completion(self.urls[sender], sender, extended[: length + 1])
                self.cold()

                def written():
                    self.master_feed.drain()
                    return required <= self.master_feed.keys

                wait(
                    written,
                    f"all {len(required)} real KV/checkpoint objects for {length} tokens",
                )
            finally:
                self.master_feed.drain()
                phase["observed_keys"] = sorted(self.master_feed.keys)
                phase["missing_keys"] = sorted(required - self.master_feed.keys)
                self.write_evidence()
            self.sync_store()

    def expected_restore(self, receiver, tokens):
        # Independent object-inventory oracle: never derive expectations from
        # Router credit, engine hits, or observed latency.
        rank = self.layouts[receiver]
        assert rank["speculative_tokens"] == rank["hash_lookahead_tokens"] == 0
        groups = {g["group_idx"]: g for g in rank["groups"] if g["prefix_cacheable"]}
        assert all(g["prefix_replay_tokens"] == 0 for g in groups.values()), rank
        access = rank["mooncake_store"]["groups"]
        partial = rank["partial_hash_hits"] and all(
            g["chunk_tokens"] == rank["hash_block_size"]
            for g in access
            if groups[g["group_idx"]]["kind"] != "mamba"
        )
        alignment = (
            rank["hash_block_size"]
            if partial
            else math.lcm(
                *(g["block_size"] for g in groups.values()),
                *(g["chunk_tokens"] for g in access),
            )
        )
        hashes = self.block_hashes(receiver, tokens)
        cap = len(tokens) - 1
        for end in range(cap // alignment * alignment, 0, -alignment):
            required = set()
            for group in access:
                kind = groups[group["group_idx"]]["kind"]
                assert kind in ("full_attention", "mamba"), group
                ends = (
                    [end]
                    if kind == "mamba"
                    else range(group["chunk_tokens"], end + 1, group["chunk_tokens"])
                )
                for stop in ends:
                    for prefix in group["object_prefixes"]:
                        required.add(prefix + hashes[stop])
            if required <= self.master_feed.keys:
                return end
        return 0

    def probe(self, receiver, tokens, expected, baseline):
        sender = 1 - receiver
        self.post(f"{self.url}/remove_worker", params={"url": self.urls[sender]})
        try:
            before = self.counters(receiver)
            log_start = len(self.router_text())
            result = self.completion(self.url, receiver, tokens)
            observation = {
                "store_binding": self.store_binding,
                "receiver": receiver,
                "request_id": result["id"],
                "prompt_token_ids": tokens,
                "prompt_tokens": len(tokens),
                "expected_restore": expected,
                "expected_credit": expected * 3 // 5,
                "cached_tokens": result["usage"]["prompt_tokens_details"][
                    "cached_tokens"
                ],
                "before": before,
                "output": result["choices"][0]["text"],
                "baseline_output": baseline["restored" if expected else "cold"],
                "cold_baseline_output": baseline["cold"],
                "baseline_kind": (
                    "matched-gpu-checkpoint" if self.hybrid and expected else "cold"
                ),
            }
            self.observations.append(observation)
            self.write_evidence()
            self.wait_accounted(receiver, before, len(tokens))
            after = self.counters(receiver)
            observation["after"] = after
            self.write_evidence()

            def credit():
                for line in self.router_text()[log_start:].splitlines():
                    fields = _log_fields(line, _DECISION_LOG)
                    if fields.get("worker") == self.urls[receiver] and fields.get(
                        "input_tokens"
                    ) == str(len(tokens)):
                        return len(tokens) - int(fields["new_prefill_tokens"]) + 1
                return None

            # Offset by one makes zero-credit observations truthy for wait().
            actual_credit = wait(credit, "exact Router KV credit") - 1
            expected_credit = expected * 3 // 5
            observation["router_credit"] = actual_credit
            self.write_evidence()
            assert actual_credit == expected_credit, (actual_credit, expected_credit)
            cached = result["usage"]["prompt_tokens_details"]["cached_tokens"]
            assert cached == expected, (cached, expected)
            assert after["external_hits"] - before["external_hits"] == expected, (
                before,
                after,
            )
            assert (
                after["failed_keys"] == before["failed_keys"]
                and after["errors"] == before["errors"]
            ), (before, after)
            assert (after["load_bytes"] > before["load_bytes"]) == (expected > 0), (
                before,
                after,
            )
            assert result["choices"][0]["text"] == observation["baseline_output"], (
                result,
                observation["baseline_output"],
            )
        finally:
            self.post(f"{self.url}/add_worker", params={"url": self.urls[sender]})

    def restore(self, sender, receiver, tokens, baseline, control=None):
        self.clean()
        self.seed(sender, tokens)
        expected = self.expected_restore(receiver, tokens)
        assert expected > 0
        self.probe(receiver, tokens, expected, baseline)
        if control is not None:
            control_tokens, control_baseline = control
            self.cold()
            self.probe(receiver, control_tokens, 3 * self.unit, control_baseline)

    def checkpoint_loss_and_rebuild(self, sender, receiver, tokens, baseline):
        self.clean()
        self.seed(sender, tokens)
        state_groups = {
            g["group_idx"]
            for g in self.layouts[receiver]["groups"]
            if g["kind"] == "mamba"
        }
        state_prefixes = {
            prefix
            for g in self.layouts[receiver]["mooncake_store"]["groups"]
            if g["group_idx"] in state_groups
            for prefix in g["object_prefixes"]
        }
        keys = [
            key
            for key in self.master_feed.keys
            if any(key.startswith(p) for p in state_prefixes)
        ]
        assert keys, "No real hybrid state checkpoints were written"
        for key in keys:
            assert self.store.remove(key, force=True) == 0, key

        def removed():
            self.master_feed.drain()
            return not (set(keys) & self.master_feed.keys)

        wait(removed, "native checkpoint removal events")
        self.cold()
        self.sync_store()
        self.probe(receiver, tokens, 0, baseline)
        # Rebuild using genuine engine writes in a freshly cleared private Store.
        self.restore(sender, receiver, tokens, baseline)

    def write_evidence(self):
        data = {
            "group": self.group,
            "stack": self.stack,
            "router_binary_sha256": self.router_sha256,
            "source_sha256": {
                path.name: hashlib.sha256(
                    path.read_bytes().replace(b"\r\n", b"\n")
                ).hexdigest()
                for path in Path(__file__).parent.glob("*.py")
            },
            "models": self.models,
            "worker_batch_invariant": self.batch_invariant,
            "store_binding": self.store_binding,
            "checkpoints": {model: self.manifest[model] for model in set(self.models)},
            "gpus": self.gpus,
            "hardware": self.hardware,
            "layouts": getattr(self, "layouts", []),
            "restore_unit": getattr(self, "unit", None),
            "observations": self.observations,
            "seed_observations": self.seed_observations,
            "baseline_observations": self.baseline_observations,
        }
        (self.directory / "evidence.json").write_text(json.dumps(data, indent=2))

    def close(self):
        self.cleanup.close()


class StoreLayoutProbe:
    """Read-only probe for vLLM 0.30.0's version-specific Store contract.

    This test intentionally uses MooncakeStoreConnector and private worker
    fields: token_dbs, _lookup_key_prefixes, _kv_cache_groups and
    coord.enable_partial_hash_hits. On every vLLM upgrade, revalidate these
    fields, their group/chunk/prefix semantics and the concrete connector
    before updating the pin. Contract drift must fail loudly; no fallback.
    """

    def mooncake_store_layout(self):
        from vllm.distributed.kv_transfer import get_kv_transfer_group
        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker import (
            MooncakeStoreConfig,
        )

        connector = get_kv_transfer_group()
        assert type(connector).__name__ == "MooncakeStoreConnector", type(connector)
        worker = connector.connector_worker
        assert worker is not None and worker.lookup_server is not None
        config = MooncakeStoreConfig.load_from_config()
        groups = []
        for db, prefixes, group in zip(
            worker.token_dbs,
            worker._lookup_key_prefixes,
            worker._kv_cache_groups,
            strict=True,
        ):
            if group.kv_cache_spec.prefix_cacheable:
                groups.append(
                    {
                        "group_idx": db.metadata.group_id,
                        "chunk_tokens": db.block_size,
                        "object_prefixes": [prefix + "@" for prefix in prefixes],
                    }
                )
        return {
            "partial_hash_hits": worker.coord.enable_partial_hash_hits,
            "access": {
                "data_master": config.master_server_address,
                "backend_id": config.master_server_address,
                "tenant_id": config.tenant_id,
                "allow_mixed_media": False,
                "groups": groups,
            },
        }
