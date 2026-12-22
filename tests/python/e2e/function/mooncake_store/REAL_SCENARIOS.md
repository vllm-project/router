# Real Mooncake Store scenario implementation

The five requested L4 x 2 groups are implemented in the
[separate real-worker suite](../mooncake_store_real/README.md).
Worker A uses one allocated GPU and B uses the other; each has TP=1.

| Large scenario | Small scenarios in both full/incomplete-block variants |
| --- | --- |
| Full / full, same model | A writes real KV; GPU-cold B restores it with positive Router credit, external hits and actual read bytes. |
| Full / full, different models | Both isolation directions, each receiver's clean output baseline and own-model restoration control. |
| Hybrid / full | Hybrid-to-full and full-to-hybrid isolation, plus both own-model restoration controls. |
| Hybrid / hybrid, same model | Cross-worker restore, real state-checkpoint removal, zero restore after losing all checkpoints, then rebuild with real writes. |
| Hybrid / hybrid, different models | Both isolation directions and own-model restoration controls using different actual weights/state layouts. |

The suite collects ten cases. It derives full and incomplete request lengths
from reported cache groups and Store chunks and applies final-token
recomputation when selecting the seeded prefix. Native events and metric
deltas verify real behavior; no mock worker or synthetic KV is used.

Each group gets its own Master using tenant `default`, rather than relying
on a tenant name without enabling Master multi-tenancy. The suite owns
and cleans only that Master's objects and its own processes.

The README provides the exact stack, pinned model download helper, launch
command, synchronization and evidence contract. Real execution results,
sampled GPU memory, durations and outstanding L4 validation are recorded
separately in [RESULTS.md](../mooncake_store_real/RESULTS.md).
CI placement remains deferred until measurements have been reviewed.
