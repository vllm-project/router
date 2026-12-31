#!/usr/bin/env python3
"""Replay batch-count and item-count routing against two mock FIFO encoders."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from math import ceil
from random import Random
from statistics import mean


BATCH_OVERHEAD_MS = 2
ITEM_SERVICE_MS = 8


@dataclass(frozen=True)
class Arrival:
    time_ms: int
    items: int
    encoder: int | None = None  # None denotes a single-item routing probe.


@dataclass(frozen=True)
class Batch:
    items: int
    start_ms: int
    finish_ms: int


@dataclass
class MockEncoder:
    pending: deque[Batch] = field(default_factory=deque)

    def advance(self, time_ms: int) -> None:
        while self.pending and self.pending[0].finish_ms <= time_ms:
            self.pending.popleft()

    def outstanding_items(self) -> int:
        return sum(batch.items for batch in self.pending)

    def submit(self, arrival: Arrival) -> Batch:
        start_ms = self.pending[-1].finish_ms if self.pending else arrival.time_ms
        finish_ms = start_ms + BATCH_OVERHEAD_MS + arrival.items * ITEM_SERVICE_MS
        batch = Batch(arrival.items, start_ms, finish_ms)
        self.pending.append(batch)
        return batch


def p95(samples: list[int]) -> int:
    return sorted(samples)[ceil(0.95 * len(samples)) - 1]


def replay(arrivals: list[Arrival], *, count_items: bool) -> dict:
    encoders = (MockEncoder(), MockEncoder())
    routes = []
    waits = []
    latencies = []
    item_gaps = []
    for arrival in arrivals:
        for encoder in encoders:
            encoder.advance(arrival.time_ms)
        if arrival.encoder is not None:
            encoders[arrival.encoder].submit(arrival)
            continue

        items = [encoder.outstanding_items() for encoder in encoders]
        scores = items if count_items else [len(encoder.pending) for encoder in encoders]
        preferred = len(routes) % len(encoders)
        target = min((preferred, 1 - preferred), key=scores.__getitem__)
        batch = encoders[target].submit(arrival)
        routes.append(target)
        waits.append(batch.start_ms - arrival.time_ms)
        latencies.append(batch.finish_ms - arrival.time_ms)
        item_gaps.append(abs(items[0] - items[1]))

    return {
        "probes": len(routes),
        "probes_by_encoder": [routes.count(index) for index in range(len(encoders))],
        "probe_routes": routes,
        "probe_queue_p95_ms": p95(waits),
        "probe_latency_p95_ms": p95(latencies),
        "mean_item_gap_at_probe_arrival": mean(item_gaps),
    }


def workload(seed: int, background_interval_ms: int, *, mixed: bool) -> list[Arrival]:
    sizes = [1, 2, 5, 8] * 60 if mixed else [1] * 240
    Random(seed).shuffle(sizes)
    background = [
        Arrival(index * background_interval_ms, size, index % 2)
        for index, size in enumerate(sizes)
    ]
    probes = [Arrival(time_ms, 1) for time_ms in range(503, background[-1].time_ms, 16)]
    # Stable sorting admits background batches before simultaneous probes.
    return sorted(background + probes, key=lambda arrival: arrival.time_ms)


def main() -> None:
    results = []
    for name, interval_ms, mixed in (
        ("single_item_control", 32, False),
        ("mixed_light", 52, True),
        ("mixed_busy", 32, True),
    ):
        for seed in range(8):
            arrivals = workload(seed, interval_ms, mixed=mixed)
            batches = replay(arrivals, count_items=False)
            items = replay(arrivals, count_items=True)
            disagreements = sum(
                left != right
                for left, right in zip(batches.pop("probe_routes"), items.pop("probe_routes"))
            )
            results.append(
                {
                    "scenario": name,
                    "seed": seed,
                    "background_interval_ms": interval_ms,
                    "background_batches": len(arrivals) - batches["probes"],
                    "background_items": sum(a.items for a in arrivals if a.encoder is not None),
                    "probe_route_disagreements": disagreements,
                    "batch_count": batches,
                    "item_count": items,
                }
            )
    print(
        json.dumps(
            {
                "batch_overhead_ms": BATCH_OVERHEAD_MS,
                "item_service_ms": ITEM_SERVICE_MS,
                "runs": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
