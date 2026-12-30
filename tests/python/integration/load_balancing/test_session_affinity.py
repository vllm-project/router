"""CPU process tests for ordinary session pins, independent of kv_aware."""

import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest
import requests

pytestmark = [pytest.mark.ready, pytest.mark.cpu, pytest.mark.integration]


def probe(url, path, key):
    response = requests.get(f"{url}/{path}", timeout=3)
    response.raise_for_status()
    return response.json()[key]


def wait_for(predicate):
    deadline = time.monotonic() + 8
    while not predicate():
        assert time.monotonic() < deadline, "worker state did not converge"
        time.sleep(0.02)


class Pool:
    def __init__(self, manager, size, release, extra_args=(), token=999):
        self.release = release
        self.token = token
        args = ["--latency-ms", "0"]
        if release:
            args += ["--hold-prompt-token", str(token), "--release-file", str(release)]
        args.extend(extra_args)
        self.procs, self.urls, self.ids = manager.start_workers(size, args)

    def counts(self):
        return [probe(url, "request_count", "count") for url in self.urls]

    def loads(self):
        return [probe(url, "get_load", "load") for url in self.urls]


def turn(
    url,
    session="sticky",
    *,
    token=1,
    header=True,
    body=True,
    chat=False,
    stream=False,
    request_id=None,
):
    headers = {}
    if header and session:
        headers["X-Session-ID"] = session
    if request_id:
        headers["X-Request-ID"] = request_id
    data = {"model": "test-model", "max_tokens": 1, "stream": stream}
    if body and session:
        data["session_params"] = {"session_id": session if body is True else body}
    if chat:
        data["messages"] = [{"role": "user", "content": "hello"}]
    else:
        data["prompt"] = [token]
    path = "chat/completions" if chat else "completions"
    response = requests.post(f"{url}/v1/{path}", headers=headers, json=data, timeout=15)
    assert response.status_code == 200, response.text
    if stream:
        assert "[DONE]" in response.text
    return response.headers["X-Worker-Id"]


@contextmanager
def held(url, pool, index, session="sticky", *, balanced=False):
    # Start on the live pin. With least_load the next unkeyed request goes
    # to the idle peer. Both must still be blocked when the probe completes.
    with ThreadPoolExecutor(2) as executor:
        pending = []
        try:
            targets = [(index, session)]
            if balanced:
                targets.append((1 - index, None))
            expected = [0] * len(pool.ids)
            for worker, key in targets:
                future = executor.submit(turn, url, key, token=pool.token)
                pending.append(future)
                expected[worker] += 1
                wait_for(lambda: future.done() or pool.loads() == expected)
                assert not future.done(), future.result()
            yield
            assert all(not task.done() for task in pending)
        finally:
            pool.release.touch()
        for task in pending:
            task.result()
        pool.release.unlink()


@pytest.mark.parametrize("mode", ["hard", "soft"])
def test_regular(mock_worker_manager, router_manager, tmp_path, mode):
    pool = Pool(mock_worker_manager, 2, tmp_path / "release")
    url = router_manager.start_router(
        worker_urls=pool.urls, policy="least_load", extra={"session_affinity": mode}
    ).url
    idle = [turn(url) for _ in range(4)]
    assert len(set(idle)) == 1
    if mode == "soft":
        with held(url, pool, pool.ids.index(idle[0]), balanced=True):
            assert turn(url) == idle[0]
    with held(url, pool, pool.ids.index(idle[0])):
        picked = turn(url)
        assert picked in pool.ids
        assert (picked == idle[0]) == (mode == "hard")
    assert turn(url) == picked


def pd_turn(url, prefill, decode, session="sticky"):
    # /request_count increments at admission, including in-flight requests.
    # Sample after any holds have reached their target and before the probe.
    before = prefill.counts()
    worker = turn(url, session)
    delta = [a - b for a, b in zip(prefill.counts(), before, strict=True)]
    assert sum(delta) == 1 and 1 in delta, delta
    return delta.index(1), decode.ids.index(worker)


@pytest.mark.parametrize(
    "p,d,prefill_count,decode_count",
    [
        ("hard", "hard", 2, 2),
        ("soft", "soft", 2, 2),
        ("hard", "off", 2, 2),
        ("soft", "off", 2, 2),
        ("off", "hard", 2, 2),
        ("off", "soft", 2, 2),
        ("hard", "soft", 2, 2),
        ("soft", "hard", 2, 2),
        ("off", "off", 2, 2),
        ("hard", "soft", 1, 2),
        ("soft", "hard", 2, 1),
        ("hard", "soft", 2, 4),
    ],
)
def test_pd(
    mock_worker_manager, router_manager, tmp_path, p, d, prefill_count, decode_count
):
    url, pools = start_pd(
        mock_worker_manager,
        router_manager,
        tmp_path,
        (p, d),
        (prefill_count, decode_count),
        "least_load",
    )
    idle = [pd_turn(url, *pools) for _ in range(4)]
    for stage, mode in enumerate((p, d)):
        assert (len({pair[stage] for pair in idle}) == 1) == (mode != "off"), idle
    for stage, mode in enumerate((p, d)):
        if mode == "off":
            continue
        # A P overlap can change the D pin. Refresh it on the same router.
        baseline = pd_turn(url, *pools)
        pool = pools[stage]
        if mode == "soft" and len(pool.ids) == 2:
            with held(url, pool, baseline[stage], balanced=True):
                assert pd_turn(url, *pools)[stage] == baseline[stage]
        with held(url, pool, baseline[stage]):
            picked = pd_turn(url, *pools)
            for i, setting in enumerate((p, d)):
                if setting == "hard":
                    assert picked[i] == baseline[i]
                elif i == stage:
                    assert picked[i] != baseline[i]
        assert pd_turn(url, *pools)[stage] == picked[stage]


def start_pd(workers, routers, tmp_path, modes, sizes, policy):
    # Distinct tokens ensure a hold reaches only the selected stage.
    pools = [
        Pool(
            workers,
            n,
            tmp_path / f"release-{i}" if modes[i] != "off" else None,
            token=999 + i,
        )
        for i, n in enumerate(sizes)
    ]
    p, d = modes
    extra = {"session_affinity": p if p == d else "off"}
    if p != d:
        extra.update(prefill_session_affinity=p, decode_session_affinity=d)
    url = routers.start_router(
        vllm_pd_disaggregation=True,
        policy=policy,
        prefill_urls=[(u, None) for u in pools[0].urls],
        decode_urls=pools[1].urls,
        prefill_policy="round_robin" if p == "off" else None,
        decode_policy="round_robin" if d == "off" else None,
        extra=extra,
    ).url
    return url, pools


@pytest.fixture
def regular(mock_worker_manager, router_manager, tmp_path):
    def start(mode="hard", policy="round_robin", size=2, args=(), **extra):
        pool = Pool(mock_worker_manager, size, tmp_path / "release", extra_args=args)
        router = router_manager.start_router(
            worker_urls=pool.urls,
            policy=policy,
            extra={"session_affinity": mode, **extra},
        )
        return router.url, pool

    return start


@pytest.mark.parametrize("mode", ["hard", "soft"])
@pytest.mark.parametrize(
    "source",
    ["header", "body", "conflict", "absent", "special", "request-id", "chat", "stream"],
)
def test_identity(regular, mode, source):
    url, pool = regular(mode, args=["--stream"] if source == "stream" else [])
    picks = []
    for i in range(4):
        key = "a:b|c-1" if source == "special" else "sticky"
        picks.append(
            turn(
                url,
                None if source == "absent" else key,
                header=source != "body",
                body=f"other-{i}" if source == "conflict" else source != "header",
                request_id=f"req-{i}" if source == "request-id" else None,
                chat=source == "chat",
                stream=source == "stream",
            )
        )
    assert set(picks) <= set(pool.ids)
    assert len(set(picks)) == (2 if source == "absent" else 1)


def finish(url, session):
    res = requests.post(
        f"{url}/finish_session", params={"session_id": session}, timeout=5
    )
    assert res.status_code == 200, res.text


@pytest.mark.parametrize("mode", ["hard", "soft"])
@pytest.mark.parametrize(
    "event", ["finish", "unknown", "expire", "refresh", "inflight", "isolation"]
)
def test_lifetime(regular, mode, event):
    url, pool = regular(
        mode, session_affinity_ttl_secs=2 if event in ("expire", "refresh") else 7200
    )
    first = turn(url)
    if event == "expire":
        time.sleep(2.2)
    elif event == "refresh":
        for _ in range(3):
            time.sleep(0.8)
            assert turn(url) == first
    elif event == "inflight":
        with held(url, pool, pool.ids.index(first)):
            finish(url, "sticky")
    elif event == "isolation":
        other = turn(url, "other")
        assert other != first
        finish(url, "other")
    else:
        finish(url, "sticky" if event == "finish" else "other")
    current = turn(url)
    assert (current != first) == (event in ("finish", "expire", "inflight"))
    assert turn(url) == current


@pytest.mark.parametrize(
    "loads,move",
    [
        ((1, 1), False),
        ((2, 1), True),
        ((3, 0), True),
        ((1, 2), False),
        ((1, 0, 0), True),
        ((1, 1, 1), False),
        ((2, 1, 1), True),
        ((1, 1, 0), True),
        ((1,), False),
    ],
)
def test_fair_share(regular, loads, move):
    # Unkeyed RR requests set the occupancy without modifying the session pin.
    url, pool = regular("soft", size=len(loads))
    check_share(url, pool, lambda key: pool.ids.index(turn(url, key)), loads, move)


@pytest.mark.parametrize(
    "p,d,stage",
    [("soft", "soft", 0), ("soft", "soft", 1), ("soft", "off", 0), ("off", "soft", 1)],
)
def test_pd_fair_share(mock_worker_manager, router_manager, tmp_path, p, d, stage):
    url, pools = start_pd(
        mock_worker_manager, router_manager, tmp_path, (p, d), (2, 2), "round_robin"
    )

    def pick(key):
        return pd_turn(url, *pools, session=key)[stage]

    for loads, move in [
        ((1, 1), False),
        ((2, 1), True),
        ((3, 0), True),
        ((1, 2), False),
    ]:
        check_share(url, pools[stage], pick, loads, move)


def check_share(url, pool, pick, loads, move):
    first = pick("sticky")
    # Align the RR cursor with the worker after the current pin, including
    # after a preceding wave has rebound the session.
    for _ in loads:
        if pick(None) == first:
            break
    order = [pick(None) for _ in loads]
    assert order[-1] == first and len(set(order)) == len(loads)
    targets = dict(zip([first, *order[:-1]], loads, strict=True))
    pending = []
    with ThreadPoolExecutor(sum(loads)) as executor:
        try:
            for level in range(max(loads)):
                for worker in order:
                    if targets[worker] <= level:
                        assert pick(None) == worker
                        continue
                    pending.append(executor.submit(turn, url, None, token=pool.token))
                    wait_for(lambda: pool.loads()[worker] == level + 1)
            assert pool.loads() == [targets[i] for i in range(len(loads))]
            picked = pick("sticky")
            assert (picked != first) == move, loads
            assert all(not task.done() for task in pending)
        finally:
            pool.release.touch()
        for future in pending:
            future.result()
        pool.release.unlink()
    assert pick("sticky") == picked


@pytest.mark.parametrize("mode", ["hard", "soft"])
@pytest.mark.parametrize("policy", ["random", "cache_aware", "round_robin"])
def test_policy(regular, mode, policy):
    url, pool = regular(mode, policy)
    first = turn(url)
    assert all(turn(url, token=i) == first for i in range(2, 6))
    with held(url, pool, pool.ids.index(first)):
        assert (turn(url) == first) == (mode == "hard")


@pytest.mark.parametrize("mode", [None, "off"])
def test_disabled(regular, mode):
    url, pool = regular(mode)
    assert {turn(url) for _ in range(4)} == set(pool.ids)


@pytest.mark.parametrize("mode", ["hard", "soft"])
@pytest.mark.parametrize("action", ["remove", "crash", "add", "restart"])
def test_worker_change(regular, router_manager, mode, action):
    url, pool = regular(mode, retry_initial_backoff_ms=5)
    first = turn(url)
    index = pool.ids.index(first)
    if action == "restart":
        router_manager.stop_all()
        restarted = router_manager.start_router(
            worker_urls=pool.urls,
            policy="round_robin",
            extra={"session_affinity": mode},
        ).url
        # Learn the new cycle, then leave the cursor pointing away from the old pin.
        cycle = [turn(restarted, None) for _ in pool.ids]
        assert set(cycle) == set(pool.ids)
        if cycle[0] == first:
            assert turn(restarted, None) == first
        expected = pool.ids[1 - index]
        assert turn(restarted) == expected
        assert turn(restarted) == expected
        return
    if action == "crash":
        pool.procs[index].kill()
        pool.procs[index].wait(timeout=5)
    else:
        router_manager.remove_worker(url, pool.urls[index])
    other = turn(url)
    assert other == pool.ids[1 - index]
    if action == "add":
        router_manager.add_worker(url, pool.urls[index])
        assert {turn(url, None) for _ in range(4)} == set(pool.ids)
    assert turn(url) == other


@pytest.mark.parametrize("scenario", ["first", "warm", "many", "soft"])
def test_concurrent(regular, scenario):
    url, pool = regular("soft" if scenario == "soft" else "hard")
    keys = ["a", "b"] if scenario == "many" else ["a"]
    pins = {} if scenario == "first" else {k: turn(url, k) for k in keys}
    with ThreadPoolExecutor(8) as executor:
        results = list(executor.map(lambda k: turn(url, k), keys * 8))
    assert set(results) <= set(pool.ids)
    if scenario == "soft":
        # Give the final overlap a known admission order. Completion order
        # of the burst cannot identify which request last changed the pin.
        current = turn(url, "a")
        with held(url, pool, pool.ids.index(current), "a"):
            rebound = turn(url, "a")
            assert rebound != current
        assert turn(url, "a") == rebound
        assert pool.loads() == [0, 0]
    elif scenario == "first":
        assert set(results) == {turn(url, "a")}
    else:
        assert results == [pins[k] for k in keys * 8]


@pytest.mark.parametrize("mode", ["hard", "soft"])
def test_all_removed(regular, router_manager, mode):
    url, pool = regular(mode, disable_retries=True)
    turn(url)
    for worker in pool.urls:
        router_manager.remove_worker(url, worker)
    before = pool.counts()
    response = requests.post(
        f"{url}/v1/completions",
        headers={"X-Session-ID": "sticky"},
        json={"model": "test-model", "prompt": [1], "max_tokens": 1},
        timeout=5,
    )
    assert response.status_code == 503, response.text
    assert pool.counts() == before
    router_manager.add_worker(url, pool.urls[0], timeout=5)
    assert turn(url) == pool.ids[0]
