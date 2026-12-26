"""Exercise P/D bypass with actual Router admission and mock worker KV events."""

import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import requests

pytestmark = [pytest.mark.ready, pytest.mark.cpu, pytest.mark.integration]
HOLD_TOKEN = 102
SHORT = "short_suffix"
BUSY = "busy_prefill"
EITHER = "short_suffix_or_busy_prefill"


def wait_for(check):
    deadline = time.monotonic() + 12
    while not check():
        assert time.monotonic() < deadline, "worker or KV index did not become ready"
        time.sleep(0.05)


@pytest.mark.parametrize("protocol", ["http", "grpc"])
@pytest.mark.parametrize(
    "policy,cached,busy,bypass",
    [
        (None, 48, False, False),
        (SHORT, 48, False, True),
        (SHORT, 16, False, False),
        (SHORT, 0, False, False),
        (BUSY, 48, False, False),
        (BUSY, 16, True, True),
        (BUSY, 0, True, False),
        (BUSY, 32, True, False),
        (EITHER, 48, False, True),
        (EITHER, 16, True, True),
        (EITHER, 48, True, True),
        (EITHER, 16, False, False),
        (EITHER, 0, True, False),
        (EITHER, 32, True, False),
    ],
)
def test_prefill_bypass(
    protocol,
    policy,
    cached,
    busy,
    bypass,
    mock_workers,
    kv_workers,
    kv_st_runtime,
    kv_tokenizer,
    router_manager,
    tmp_path,
):
    # A 64-token prompt leaves 25% or 75% uncached around the default 70% cutoff.
    prompt = list(range(1, 65))
    extra = {
        "worker_startup_check_interval": 1,
        "disable_retries": True,
        "pd_bypass_policy": policy,
    }
    if policy in (BUSY, EITHER):
        extra["pd_bypass_p_busy_ratio"] = 0.8
    if cached == 32:
        # A short, verified suffix must still respect the absolute token limit.
        extra["pd_bypass_d_max_tokens"] = 24

    if protocol == "grpc":
        p = kv_workers(events_enabled=False, max_batched_tokens=32)
        d = kv_workers(block_size=16)
        prefill, decode = p.url, d.url

        def counts():
            return len(p.captured), len(d.captured)
    else:
        release = tmp_path / "release"
        args = ["--max-batched-tokens", "32"]
        if busy:
            args += [
                "--hold-prompt-token",
                str(HOLD_TOKEN),
                "--release-file",
                str(release),
            ]
        _, [prefill], _ = mock_workers(n=1, args=args)
        _, [decode], _ = mock_workers(n=1, args=["--kv-block-size", "16"])

        def counts():
            return tuple(
                requests.get(url + "/request_count", timeout=3).json()["count"]
                for url in (prefill, decode)
            )

    router = router_manager.start_router(
        policy="power_of_two",
        decode_policy="kv_aware",
        vllm_pd_disaggregation=True,
        prefill_urls=[(prefill, None)],
        decode_urls=[decode],
        router_bin=str(kv_st_runtime[1]),
        extra=extra,
        env={
            "VLLM_ROUTER_TOKENIZER": str(kv_tokenizer),
            "NO_PROXY": "127.0.0.1,localhost",
        },
    )

    def send(tokens):
        response = requests.post(
            router.url + "/v1/completions",
            timeout=20,
            json={"model": "test-model", "prompt": tokens, "max_tokens": 2},
        )
        assert response.status_code == 200, response.text
        assert response.json()["choices"]

    def metric(key):
        response = requests.get(
            f"http://127.0.0.1:{router.prometheus_port}/metrics", timeout=3
        )
        response.raise_for_status()
        return sum(
            float(line.split()[-1])
            for line in response.text.splitlines()
            if line.startswith("vllm_router_" + key)
        )

    if policy in (BUSY, EITHER):
        # Capacity discovery is asynchronous. A cold probe checks the current
        # budget without crediting any part of the target prompt.
        def capacity_ready():
            send([101] * 64)
            return metric('pd_prefill_capacity_checks_total{available="true"}') > 0

        wait_for(capacity_ready)
    if cached:
        if protocol == "grpc":
            d.wait_subscribed()
            d.publish([d.store(prompt[:cached])])
        else:
            requests.post(decode + "/kv_wait_subscribed", timeout=15).raise_for_status()
            requests.post(
                decode + "/kv_store", json={"token_ids": prompt[:cached]}, timeout=3
            ).raise_for_status()
        wait_for(lambda: metric('kv_events_total{event_type="stored",status="ok"}') > 0)

    def check_route():
        limit = 'pd_prefill_bypass_skipped_total{reason="token_limit"}'
        before_limit = metric(limit)
        before_p, before_d = counts()
        send(prompt)
        assert counts() == (before_p + int(not bypass), before_d + 1)
        if busy and not bypass:
            assert metric(limit) == before_limit + 1
        assert metric('pd_prefill_bypass_total{result="accepted"}') == int(bypass)

    if not busy:
        check_route()
        return
    # Hold an unrelated cold request on P above its 32-token budget.
    if protocol == "grpc":
        gate = p.hold_next()
    with ThreadPoolExecutor(max_workers=1) as pool:
        held = pool.submit(send, [HOLD_TOKEN] * 64)
        try:
            if protocol == "grpc":
                assert gate.entered.wait(10)
            else:
                wait_for(
                    lambda: (
                        requests.get(prefill + "/get_load", timeout=3).json()["load"]
                        == 1
                    )
                )
            check_route()
        finally:
            if protocol == "grpc":
                p.drop_gate(gate)
            else:
                release.touch()
        held.result()
