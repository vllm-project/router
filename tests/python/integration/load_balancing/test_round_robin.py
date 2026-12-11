import collections

import pytest
import requests

from tests.python.helpers.client import completion

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


@pytest.mark.integration
def test_round_robin_distribution(mock_worker_manager, router_manager):
    procs, urls, ids = mock_worker_manager.start_workers(n=3)

    rh = router_manager.start_router(worker_urls=urls, policy="round_robin")

    counts = collections.Counter()
    with requests.Session() as s:
        for i in range(30):
            r = s.post(
                f"{rh.url}/v1/completions",
                json={
                    "model": "test-model",
                    "prompt": f"hello {i}",
                    "max_tokens": 1,
                    "stream": False,
                },
            )
            assert r.status_code == 200
            wid = r.headers.get("X-Worker-Id") or r.json().get("worker_id")
            assert wid in ids
            counts[wid] += 1

    # Expect near-even distribution across 3 workers
    # 30 requests -> ideally 10 each; allow small tolerance ±3
    for wid in ids:
        assert 7 <= counts[wid] <= 13, counts


@pytest.mark.integration
@pytest.mark.parametrize("policy", ["round_robin", "power_of_two", "kv_aware"])
def test_worker_replacement_does_not_grow_routing_series(
    mock_worker_manager, router_manager, policy
):
    _, urls, worker_ids = mock_worker_manager.start_workers(n=4)
    # Power-of-two needs two workers at startup. Keep one active while
    # replacing it with addresses the exporter has never seen.
    router = router_manager.start_router(worker_urls=[urls[0], urls[3]], policy=policy)
    router_manager.remove_worker(router.url, urls[3])
    listing = requests.get(f"{router.url}/list_workers", timeout=5)
    listing.raise_for_status()
    slot = listing.json()["worker_load_slots"][urls[0]]
    metrics_url = f"http://127.0.0.1:{router.prometheus_port}/metrics"

    def replace_and_scrape(previous, index):
        router_manager.remove_worker(router.url, urls[previous])
        router_manager.add_worker(router.url, urls[index], timeout=10)
        listing = requests.get(f"{router.url}/list_workers", timeout=5)
        listing.raise_for_status()
        assert listing.json() == {
            "urls": [urls[index]],
            "worker_load_slots": {urls[index]: slot},
        }
        assert completion(router.url, f"probe-{index}", timeout=5) == worker_ids[index]
        response = requests.get(metrics_url, timeout=5)
        response.raise_for_status()
        return {
            line.rsplit(" ", 1)[0]
            for line in response.text.splitlines()
            if line and not line.startswith("#")
        }

    # Exercise removal, registration and a successful request before taking
    # the baseline so a lazily registered metric is already present.
    before = replace_and_scrape(0, 1)
    after = replace_and_scrape(1, 2)
    assert after == before
    assert f'vllm_router_worker_load{{worker="{slot}"}}' in after
    assert (
        f'vllm_router_policy_decisions_total{{policy="{policy}",worker="{slot}"}}'
        in after
    )
    assert f'vllm_router_worker_health{{worker="{slot}"}}' in after
    assert f'vllm_router_cb_state{{worker="{slot}"}}' in after
    assert (
        f'vllm_router_cb_outcomes_total{{worker="{slot}",outcome="success"}}' in after
    )
    if policy == "round_robin":
        assert f'vllm_router_processed_requests_total{{worker="{slot}"}}' in after
    else:
        assert f'vllm_router_running_requests{{worker="{slot}"}}' in after
