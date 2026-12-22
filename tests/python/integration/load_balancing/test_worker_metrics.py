import pytest
import requests

from tests.python.helpers.client import completion

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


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
            if 'worker="' in line and not line.startswith("#")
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
    if policy in ("round_robin", "power_of_two"):
        assert f'vllm_router_processed_requests_total{{worker="{slot}"}}' in after
    if policy != "round_robin":
        assert f'vllm_router_running_requests{{worker="{slot}"}}' in after


@pytest.mark.integration
def test_url_worker_metrics_keep_dashboard_selectors(
    mock_worker_manager, router_manager
):
    _, urls, ids = mock_worker_manager.start_workers(n=1)
    router = router_manager.start_router(
        worker_urls=urls, extra={"worker_metric_label": "url"}
    )
    listing = requests.get(f"{router.url}/list_workers", timeout=5)
    listing.raise_for_status()
    assert listing.json() == {"urls": urls, "worker_load_slots": {}}
    assert completion(router.url, "request", timeout=5) == ids[0]

    def scrape():
        response = requests.get(
            f"http://127.0.0.1:{router.prometheus_port}/metrics", timeout=5
        )
        response.raise_for_status()
        return set(response.text.splitlines())

    worker = f'{{worker="{urls[0]}"}}'
    load = f"vllm_router_worker_load{worker}"
    status = {
        f"vllm_router_worker_health{worker} 1",
        f"vllm_router_cb_state{worker} 0",
    }
    before = scrape()
    assert status <= before
    assert any(line.startswith(load) for line in before)
    assert f"vllm_router_processed_requests_total{worker} 1" in before
    assert (
        f'vllm_router_cb_outcomes_total{{worker="{urls[0]}",outcome="success"}} 1'
        in before
    )

    router_manager.remove_worker(router.url, urls[0])
    assert router_manager.list_workers(router.url) == []
    after = scrape()
    assert status <= after
    assert f"{load} 0" in after
