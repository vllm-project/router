#!/usr/bin/env python3
"""Replay the #659 soft affinity rule and a per-session sticky-hit cap."""

from __future__ import annotations

import json
from collections import Counter, deque
from dataclasses import dataclass
from math import ceil
from random import Random


WORKERS = 4
SESSIONS = 24
MEASURE_FROM_MS = 400
DURATION_MS = 5200


@dataclass(frozen=True)
class Request:
    arrival_ms: int
    session: int  # Session 0 is the burst source.
    service_ms: int


@dataclass(frozen=True)
class Pending:
    session: int
    finish_ms: int


def holds_under_fair_share(loads: list[int], pinned: int) -> bool:
    # #659 retains the pin strictly below ceil((sum(load) + 1) / width).
    return loads[pinned] * len(loads) < sum(loads) + 1


def route(
    session: int,
    pins: dict[int, int],
    queues: list[deque[Pending]],
    eligible: list[int],
    cap: int | None,
    *,
    require_lighter_worker: bool = False,
) -> tuple[int, bool]:
    """Return the selected worker and whether the cap bypassed a sticky hit."""
    pinned = pins.get(session)
    bypass = False
    if pinned is not None and pinned in eligible:
        loads = [len(queues[worker]) for worker in eligible]
        if holds_under_fair_share(loads, eligible.index(pinned)):
            pinned_inflight = sum(pending.session == session for pending in queues[pinned])
            if cap is None or pinned_inflight < cap:
                return pinned, False
            alternatives = [
                worker
                for worker in eligible
                if worker != pinned
                and (not require_lighter_worker or len(queues[worker]) < len(queues[pinned]))
            ]
            if not alternatives:
                return pinned, False
            eligible = alternatives
            bypass = True

    # With least_load under affinity, #659 places by active session count.
    session_counts = Counter(pins.values())
    return min(eligible, key=lambda worker: session_counts[worker]), bypass


def workload(seed: int, normal_period_ms: int, burst_width: int) -> list[Request]:
    rng = Random(seed)
    arrivals = []
    for session in range(1, SESSIONS + 1):
        phase = rng.randrange(normal_period_ms)
        arrivals.extend(
            Request(time_ms, session, 8) for time_ms in range(phase, DURATION_MS, normal_period_ms)
        )
    for time_ms in range(MEASURE_FROM_MS + 37, DURATION_MS, 240):
        arrivals.extend([Request(time_ms + rng.randrange(16), 0, 28)] * burst_width)
    return sorted(arrivals, key=lambda request: request.arrival_ms)


def replay(
    arrivals: list[Request], *, seed: int, cap: int | None, require_lighter_worker: bool = False
) -> dict:
    queues: list[deque[Pending]] = [deque() for _ in range(WORKERS)]
    pins: dict[int, int] = {}
    rng = Random(seed)
    waits: list[list[int]] = [[], []]
    retained = [0, 0]
    returning = [0, 0]
    bypasses = [0, 0]
    bypasses_to_higher_load = [0, 0]
    for request in arrivals:
        for queue in queues:
            while queue and queue[0].finish_ms <= request.arrival_ms:
                queue.popleft()

        eligible = rng.sample(range(WORKERS), WORKERS)
        old_pin = pins.get(request.session)
        worker, bypass = route(
            request.session, pins, queues, eligible, cap, require_lighter_worker=require_lighter_worker
        )
        if not bypass:
            pins[request.session] = worker

        higher_load = bypass and old_pin is not None and len(queues[worker]) > len(queues[old_pin])
        start_ms = queues[worker][-1].finish_ms if queues[worker] else request.arrival_ms
        queues[worker].append(Pending(request.session, start_ms + request.service_ms))
        if request.arrival_ms >= MEASURE_FROM_MS:
            group = int(request.session == 0)
            waits[group].append(start_ms - request.arrival_ms)
            returning[group] += old_pin is not None
            retained[group] += worker == old_pin
            bypasses[group] += bypass
            bypasses_to_higher_load[group] += higher_load

    return {
        group: {
            "requests": len(waits[idx]),
            "queue_p95_ms": sorted(waits[idx])[ceil(0.95 * len(waits[idx])) - 1],
            "returning_requests": returning[idx],
            "prior_pin_matches": retained[idx],
            "cap_bypasses": bypasses[idx],
            "cap_bypasses_to_higher_load": bypasses_to_higher_load[idx],
        }
        for idx, group in enumerate(("ordinary", "hot"))
    }


def main() -> None:
    runs = []
    for scenario, normal_period_ms, burst_width in (
        ("serial_control", 160, 1),
        ("light_burst", 160, 8),
        ("busy_burst", 80, 8),
    ):
        for seed in range(8):
            arrivals = workload(seed, normal_period_ms, burst_width)
            runs.append(
                {
                    "scenario": scenario,
                    "seed": seed,
                    "normal_period_ms": normal_period_ms,
                    "burst_width": burst_width,
                    "fair_share": replay(arrivals, seed=seed, cap=None),
                    "cap_2": replay(arrivals, seed=seed, cap=2),
                    "cap_2_lighter_only": replay(arrivals, seed=seed, cap=2, require_lighter_worker=True),
                }
            )
    print(json.dumps({"workers": WORKERS, "runs": runs}, indent=2))


if __name__ == "__main__":
    main()
