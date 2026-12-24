"""Run after the existing 1P1D smoke, reusing its workers and a fresh Router."""

import argparse
import time
from typing import NamedTuple

import requests

from tests.python.helpers.router_manager import RouterManager


class Snapshot(NamedTuple):
    prefill: float
    decode: float
    accepted: float
    stored: float
    replayed: float


def snapshot(router):
    response = requests.get(
        f"http://127.0.0.1:{router.prometheus_port}/metrics", timeout=5
    )
    response.raise_for_status()
    lines = response.text.splitlines()

    def counter(name):
        return sum(
            float(line.split()[-1])
            for line in lines
            if line.startswith("vllm_router_" + name)
        )

    return Snapshot(
        counter("pd_prefill_requests_total{"),
        counter("pd_decode_requests_total{"),
        counter('pd_prefill_bypass_total{result="accepted"}'),
        counter('kv_events_total{event_type="stored",status="ok"}'),
        counter('kv_replay_outcomes_total{outcome="applied"}'),
    )


def wait_for_kv(router, previous, field):
    deadline = time.monotonic() + 20
    while True:
        current = snapshot(router)
        if getattr(current, field) > getattr(previous, field):
            return current
        if time.monotonic() >= deadline:
            raise AssertionError(f"No Decode {field} progress: {previous} -> {current}")
        time.sleep(0.1)


def check_pair(router, model, path, cold, warm):
    # Only D publishes. Wait for a completed replay after the previous traffic
    # (sanity or the preceding pair) before taking the cold request baseline.
    before = wait_for_kv(router, snapshot(router), "replayed")
    for payload, expected in [(cold, (1, 1, 0)), (warm, (0, 1, 1))]:
        response = requests.post(
            router.url + path,
            json=dict(model=model, max_tokens=8, temperature=0, **payload),
            timeout=120,
        )
        response.raise_for_status()
        assert response.json()["choices"], response.text
        after = snapshot(router)
        delta = tuple(a - b for a, b in zip(after[:3], before[:3]))
        print(path, "P, D, accepted", delta, flush=True)
        assert delta == expected, (path, expected, delta)
        if payload is cold and after.stored <= before.stored:
            after = wait_for_kv(router, before, "stored")
        before = after


def main():
    parser = argparse.ArgumentParser()
    for name in ("router", "prefill", "decode", "model", "topic", "block-size"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    extra = {
        "worker_startup_check_interval": 1,
        "intra_node_data_parallel_size": 1,
        "pd_bypass_policy": "short_suffix",
        "disable_retries": True,
    }
    if args.decode.startswith("http://"):
        # Stock HTTP 0.30 needs explicit source metadata. gRPC discovers it.
        extra.update(
            pd_kv_events=f"{args.decode}=tcp://127.0.0.1:5557",
            kv_event_replay_source=f"{args.decode}=tcp://127.0.0.1:5558",
            kv_event_topic=f"{args.decode}={args.topic}",
            kv_event_model=args.model,
            kv_event_block_size=args.block_size,
        )
    manager = RouterManager()
    try:
        router = manager.start_router(
            router_bin=args.router,
            policy="power_of_two",
            decode_policy="kv_aware",
            vllm_pd_disaggregation=True,
            prefill_urls=[(args.prefill, None)],
            decode_urls=[args.decode],
            extra=extra,
            timeout=120,
        )
        prefix = list(range(1000, 1257))
        check_pair(
            router,
            args.model,
            "/v1/completions",
            {"prompt": prefix},
            {"prompt": prefix + [1300, 1301]},
        )

        def chat(suffix):
            return {
                "messages": [
                    {"role": "user", "content": "Explain gravity. " * 100 + suffix}
                ]
            }

        check_pair(
            router, args.model, "/v1/chat/completions", chat(""), chat("More details.")
        )
    finally:
        manager.stop_all()


if __name__ == "__main__":
    main()
