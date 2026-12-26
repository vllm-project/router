# A per-session cap on soft affinity

[Router #635, follow-up 8](https://github.com/vllm-project/router/issues/635#issuecomment-7184092548)
proposes bypassing a pin when a session already has several requests in flight.
This replay measures whether the extra check helps ordinary sessions sharing a
pool with one bursty session. It evaluates the decision before choosing a
runtime implementation.

## Policies compared

1. **Fair share.** Replay the healthy-worker selection rules from [#659 at
   `919af41`](https://github.com/herotai214/router/blob/919af4125cbe61c4ccdde380c6b576906b264c40/src/session_affinity.rs)
   with `least_load`. The worker keeps its pin if its request count is strictly
   below `ceil((sum(request counts) + 1) / worker count)`. Outside that path,
   the [HTTP router](https://github.com/herotai214/router/blob/919af4125cbe61c4ccdde380c6b576906b264c40/src/routers/http/router.rs)
   chooses by the number of active session pins and binds the session to the result.
2. **Cap 2.** If fair share would retain the pin and the same session already
   has two outstanding requests on that worker, apply the same placement
   score to the other eligible workers. This overflow leaves the pin in place.
3. **Cap 2, lighter only.** Restrict the overflow candidates to workers with
   strictly fewer outstanding requests than the pinned worker. If none exist,
   retain the pin.

The cap applies to the sticky-hit branch. Fair-share rebinds follow their
usual selection rule. The current worker retains the request when it is the
sole eligible candidate. A future implementation would need to reserve
under the per-key admission guard and retain the reservation until completion
or local cancellation. Reservations should belong to the worker registration
and request attempt so a late release cannot decrement work on a newer pin.

## Replay

```bash
python3 benches/backend/bench_session_affinity_cap.py > session-affinity-cap-results.json
python3 -m unittest discover -s benches/backend -p 'test_session_affinity_cap.py' -v
```

Four healthy FIFO mock workers each serve one request at a time. The worker
load includes both queued and executing requests. Twenty-four ordinary
sessions send 8 ms requests periodically, with a seeded phase per session.
After the 400 ms warmup, the hot session sends one or eight 28 ms requests at a
time, every 240 ms. Admissions stop at 5,200 ms. Each arm sees the same arrival
trace, service times and per-request randomized worker tie order. Queue delay
is the time from arrival to service start on the selected worker.

Each cell below is the median of eight per-seed ordinary-session queue P95s in
simulated milliseconds. The paired delta range compares each cap with fair
share on the same seed.

| Load | Ordinary requests per replay | Fair share | Cap 2 | Cap 2, lighter only | Paired delta range, cap 2 / lighter only |
| --- | ---: | ---: | ---: | ---: | --- |
| Serial control, period 160 ms | 720 | 0 | 0 | 0 | 0 / 0 |
| Light burst, period 160 ms | 720 | 425.5 | 407.5 | 429 | −36 to 0 / −98 to +55 |
| Busy burst, period 80 ms | 1,440 | 770 | 923.5 | 856.5 | −223 to +639 / −464 to +435 |

The ordinary-session P95 moved in both directions across busy seeds. Of the
124 busy-run bypasses in the unrestricted arm, 120 selected a worker with more
outstanding requests than the current pin. This can happen because the
fallback ranks by active session pins. The lighter-worker arm recorded nine
bypasses in its own replay, all to workers with fewer outstanding requests.
Among returning hot-session requests in
the busy case, the share routed to their prior pin was **77.36%**, **77.44%**
and **71.86%** across the three arms, respectively. The serial control saw no
bypasses. The JSON includes the paired hot-session queue P95s and counts.

These results expose a trade-off in the replacement-worker choice. They do
not establish a reliable queue improvement from either cap in this workload.
The simulation uses serialized admission, fixed service times and no
prefix-cache cost. Prior-pin agreement measures placement, and cache hits
would need to be measured separately. A runtime change would need paired
serving results on a representative workload, including request completion,
TTFT and cache reuse.
